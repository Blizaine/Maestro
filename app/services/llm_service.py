"""Manage local writer subprocesses and remote providers through their chat APIs."""

import os
import gc
import time
import copy
import subprocess
import threading
import logging
import requests
from contextlib import contextmanager
from typing import Optional
from urllib.parse import urlparse

from services import qwen4_wangp
from services.text_integrity import repair_text
from promptbench.trace import traced, record_payload, record_metrics, record_response
from services.dialogue_timing import (
    DIALOGUE_DEFAULT_WORDS_PER_SECOND,
    DIALOGUE_MAX_WORDS_PER_SECOND,
)
from services.h3_story_ledger import normalize_h3_dialogue_tags
from services.h3_performance_audio import (
    performance_audio_guidance,
    enforce_h3_performance_audio,
    has_h3_performance_audio,
)

logger = logging.getLogger(__name__)

# Singleton state
_process: Optional[subprocess.Popen] = None
_lock = threading.RLock()
_model_id: str = ""
_device: str = ""
_server_port: int = 0
_vision_available: bool = False
_mtp_acceleration: bool = False
_runtime_details: dict = {}

# Rolling tail of llama-server's stdout/stderr, drained by a background
# thread once the server is up. Two jobs: (1) keep the OS pipe from
# filling — an undrained PIPE deadlocks the server after ~64 KB of logs,
# which looked like a permanent "frozen at Planning…" hang on long runs;
# (2) give us the last lines to quote when the subprocess dies mid-request
# so the pipeline error is actionable instead of a bare ConnectionError.
import collections as _collections
_server_log: "_collections.deque[str]" = _collections.deque(maxlen=200)
_log_reader: Optional[threading.Thread] = None

_GEMMA_TEMPLATE_COMPAT_MARKER = "detected an outdated gemma4 chat template"


def _is_benign_gemma_template_warning(line: str) -> bool:
    """Identify llama.cpp's non-fatal Gemma 4 compatibility notice."""

    return _GEMMA_TEMPLATE_COMPAT_MARKER in str(line or "").lower()

# Provider state: "local" | "remote" | "openai" | "anthropic"
_provider: str = "local"
_remote_url: str = ""       # Base URL for remote/OpenAI-compatible servers
_api_key: str = ""           # API key for OpenAI/Anthropic

# Auto-unload idle timer
_idle_timer: Optional[threading.Timer] = None
_idle_timeout: float = 60.0  # seconds before auto-unload
_idle_generation: int = 0
_active_uses: int = 0

# Streaming state — accumulates tokens during generation
_stream_buffer: str = ""
_stream_done: bool = True
_stream_lock = threading.Lock()

# Last call state — for pipeline dashboard capture. The user prompt is
# captured alongside the system prompt so the Director Dashboard can
# render the full LLM input (system + user) for each pass, not just
# the system prompt. Without _last_user_prompt the dashboard's "Pass 1
# System Prompt" view was misleading — users saw only the rules, not
# the actual concept the LLM was being asked to expand into a script.
_last_system_prompt: str = ""
_last_user_prompt: str = ""
_last_thinking_text: str = ""
_last_generation_metrics: dict = {}

# Defaults — Gemma 4 4B as of 2026-05-03. Smaller (~5 GB weights vs the
# Qwen3.5 9B Opus build's ~6.85 GB), runs comfortably on lower-VRAM
# machines, and is fast enough that Director planning feels snappy
# rather than ponderous. Keep these in sync with the matching MODELS
# entry below (Abhiray/gemma-4-E4B-it-heretic-GGUF).
DEFAULT_HF_REPO = "Abhiray/gemma-4-E4B-it-heretic-GGUF"
DEFAULT_GGUF_FILE = "gemma-4-E4B-it-heretic-Q4_K_M.gguf"
DEFAULT_MMPROJ_FILE = "mmproj-F16.gguf"
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE_DIR = os.path.join(_BASE_DIR, "..", "ckpts", "llm")
DEFAULT_BIN_DIR = os.path.join(DEFAULT_CACHE_DIR, "bin")

import re as _re
# Matches all common thinking/reasoning tag patterns used by various models
_THINKING_TAG_RE = _re.compile(
    r"<(?:think|thinking|seed:think|reasoning|reflection)>[\s\S]*?"
    r"</(?:think|thinking|seed:think|reasoning|reflection)>\s*",
    _re.IGNORECASE,
)
_THINKING_INNER_RE = _re.compile(
    r"<(?:think|thinking|seed:think|reasoning|reflection)>\s*([\s\S]*?)"
    r"</(?:think|thinking|seed:think|reasoning|reflection)>",
    _re.IGNORECASE,
)
_THINKING_TAG_UNCLOSED_RE = _re.compile(
    r"<(?:think|thinking|seed:think|reasoning|reflection)>[\s\S]*$",
    _re.IGNORECASE,
)
# Gemma 4 thinking tags: <|channel>thought\n...<channel|>
_GEMMA_THINKING_RE = _re.compile(
    r"<\|channel>thought\n[\s\S]*?<channel\|>\s*",
)
_GEMMA_THINKING_UNCLOSED_RE = _re.compile(
    r"<\|channel>thought\n[\s\S]*$",
)
# Capture-group variant — pulls the thought content WITHOUT the channel
# markers, so the dashboard can render thinking text cleanly. Used by
# the streaming finalizer; the strip-tags variants above keep their
# original non-capturing form to stay compatible with re.sub.
_GEMMA_THINKING_INNER_RE = _re.compile(
    r"<\|channel>thought\n([\s\S]*?)<channel\|>",
)

def _strip_thinking_tags(text: str) -> str:
    """Strip all known thinking/reasoning tag patterns from LLM output."""
    text = _THINKING_TAG_RE.sub("", text)
    text = _THINKING_TAG_UNCLOSED_RE.sub("", text)
    text = _GEMMA_THINKING_RE.sub("", text)
    text = _GEMMA_THINKING_UNCLOSED_RE.sub("", text)
    return text

# ─── VRAM estimator ────────────────────────────────────────────────────
# Each registry entry below carries:
#   weights_gb: GB on disk for the .gguf weights (≈ VRAM when loaded)
#   mmproj_gb:  GB for the vision projector (0 if no mmproj)
#   arch:       key into LLM_ARCHITECTURES used to size the KV cache
# Plus optional extra_flags whose -c / --cache-type-{k,v} values are
# parsed for the KV cache. The size_hint string in the dropdown is built
# at module load by _build_size_hint(info) so it always reflects the
# *configured* context — change the -c flag and the hint updates with it.

# Approximate per-architecture parameters used for KV-cache sizing.
# Formula: kv_bytes = 2 * layers * kv_heads * head_dim * ctx * dtype_bytes
# `sliding_window` (if set) caps the per-token cache for "local" layers
# at that window size, while `global_layer_ratio` is the fraction of
# layers that use full context — Gemma 3/4 alternate ~5 local : 1 global.
LLM_ARCHITECTURES = {
    # (layers, kv_heads, head_dim, sliding_window or None, global_layer_ratio)
    "qwen3-2b":   {"layers": 28, "kv_heads": 4,  "head_dim": 128, "sliding_window": None, "global_layer_ratio": 1.0},
    "qwen3-4b":   {"layers": 36, "kv_heads": 8,  "head_dim": 128, "sliding_window": None, "global_layer_ratio": 1.0},
    "qwen3-9b":   {"layers": 36, "kv_heads": 8,  "head_dim": 128, "sliding_window": None, "global_layer_ratio": 1.0},
    "qwen3-27b":  {"layers": 48, "kv_heads": 8,  "head_dim": 128, "sliding_window": None, "global_layer_ratio": 1.0},
    # Qwen3.8-27B is a hybrid stack: 48 recurrent Gated-DeltaNet layers
    # plus 16 full-attention layers. Only the latter allocate the regular
    # K/V cache estimated here. The recurrent state has a separate, much
    # smaller allocation managed by llama.cpp.
    "qwen38-27b": {"layers": 16, "kv_heads": 4,  "head_dim": 256, "sliding_window": None, "global_layer_ratio": 1.0},
    # Qwen4 has ten sparse-attention layers. The estimate excludes separate
    # indexer buffers, recurrent state, and GPU workspace.
    "qwen4-35b": {"layers": 10, "kv_heads": 2, "head_dim": 256, "sliding_window": None, "global_layer_ratio": 1.0},
    # Gemma 3/4: 5:1 local:global attention pattern, local window 4096.
    # Most layers' KV is bounded by the window regardless of total ctx.
    "gemma4-2b":  {"layers": 26, "kv_heads": 4,  "head_dim": 256, "sliding_window": 4096, "global_layer_ratio": 1/6},
    "gemma4-4b":  {"layers": 34, "kv_heads": 4,  "head_dim": 256, "sliding_window": 4096, "global_layer_ratio": 1/6},
    # Gemma 4 12B "unified" — 48 layers per the model card. kv_heads/head_dim
    # mirror Gemma 3 12B as an approximation; this only feeds the VRAM size hint,
    # not functional loading, so refine if the real config differs.
    "gemma4-12b": {"layers": 48, "kv_heads": 8,  "head_dim": 256, "sliding_window": 4096, "global_layer_ratio": 1/6},
    "gemma4-27b": {"layers": 62, "kv_heads": 16, "head_dim": 128, "sliding_window": 4096, "global_layer_ratio": 1/6},
}


def _kv_dtype_bytes(t: str) -> float:
    """Bytes per KV cache element for llama.cpp cache-type strings."""
    t = (t or "").lower().strip()
    return {
        "f32":  4.0, "fp32": 4.0,
        "f16":  2.0, "fp16": 2.0, "bf16": 2.0,
        "q8_0": 1.0625,
        "q5_0": 0.6875, "q5_1": 0.6875,
        "q4_0": 0.5625, "q4_1": 0.5625,
    }.get(t, 2.0)


def _estimate_kv_gb(arch_key: str, extra_flags: list) -> float:
    """Estimate KV cache size in GB for the given arch + llama.cpp flags.

    Uses a realistic-usage context cap rather than the configured maximum.
    llama.cpp lazy-grows the KV cache as tokens are processed, so a model
    configured with `-c 262144` only allocates that full 13+ GB if a user
    actually fills 256k tokens of conversation. Empirical measurement
    (e.g. Qwen3.6 27B @ 256k → 21.8 GB total) shows real KV usage tracks
    typical session lengths much more closely than the configured max.
    Capping at 64k gives a number that buckets correctly to the GPU tier
    a user actually needs to run the model comfortably.
    """
    arch = LLM_ARCHITECTURES.get(arch_key)
    if not arch:
        return 0.0
    # Defaults match llama.cpp's: ctx=4096, fp16 cache.
    ctx = 4096
    cache_dtype = "f16"
    flags = list(extra_flags or [])
    for i, f in enumerate(flags):
        if f == "-c" and i + 1 < len(flags):
            try:
                ctx = int(flags[i + 1])
            except (TypeError, ValueError):
                pass
        elif f in ("--cache-type-k", "--cache-type-v") and i + 1 < len(flags):
            cache_dtype = flags[i + 1]  # assume k & v match (they do in our configs)
    # Cap at 64k for the estimate. Models configured with bigger contexts
    # (e.g. 256k Qwen) won't actually use that much KV in typical use,
    # and bucketing the estimate to a GPU tier becomes more accurate
    # this way. Bumping a model's -c above 64k won't change the
    # displayed VRAM tier — that's deliberate.
    TYPICAL_USAGE_CTX_CAP = 65536
    effective_ctx = min(ctx, TYPICAL_USAGE_CTX_CAP)
    bpe = _kv_dtype_bytes(cache_dtype)
    layers = arch["layers"]
    kv_heads = arch["kv_heads"]
    head_dim = arch["head_dim"]
    window = arch.get("sliding_window")
    global_ratio = arch.get("global_layer_ratio", 1.0)
    if window and effective_ctx > window and global_ratio < 1.0:
        # Mixed local/global attention (Gemma): apportion KV between
        # local layers (capped at the window) and global layers (full ctx).
        global_layers = max(1, round(layers * global_ratio))
        local_layers = layers - global_layers
        bytes_total = 2 * bpe * kv_heads * head_dim * (
            global_layers * effective_ctx + local_layers * window
        )
    else:
        bytes_total = 2 * layers * kv_heads * head_dim * effective_ctx * bpe
    return bytes_total / (1024 ** 3)


# Standard consumer/workstation GPU VRAM tiers. A model's displayed
# requirement is rounded UP to the smallest tier that comfortably runs
# it. This communicates "what GPU do I need?" much better than a precise
# decimal — a user with a 12 GB card sees "12 GB VRAM" and immediately
# knows it fits, vs. seeing "9.96 GB" and having to do mental math about
# headroom.
#
# Headroom note: the bucket is the recommended *minimum*. Maestro's
# generation pipelines also need VRAM concurrently if you're running an
# LLM during video gen — in that case, pick a card with the LLM's bucket
# size PLUS your video model's footprint, or run the LLM on a remote
# host.
GPU_VRAM_TIERS = (6, 8, 12, 16, 24, 32, 48, 80)


def _bucket_to_tier(gb: float) -> int:
    """Round a measured-or-estimated VRAM total up to the smallest GPU
    tier that fits it. Returns 6 for tiny models, 80 for very large.
    Beyond 80 GB it just rounds up to the next 16 GB step."""
    for tier in GPU_VRAM_TIERS:
        if gb <= tier:
            return tier
    last = GPU_VRAM_TIERS[-1]
    extra = gb - last
    return last + int(((extra + 15.999) // 16) * 16)


def _build_size_hint(info: dict) -> str:
    """Compose the dropdown's '~N GB VRAM' string from registry metadata.

    Bucketed to standard GPU tiers (6 / 8 / 12 / 16 / 24 / 32 / 48 / 80)
    rather than reporting a precise estimate, so users can match their
    hardware at a glance. Falls back to a manual `size_hint` field if
    the entry doesn't carry enough metadata to compute (e.g. legacy
    entries or remote models).
    """
    if "weights_gb" not in info:
        return info.get("size_hint", "")
    weights = float(info.get("weights_gb", 0))
    mmproj = float(info.get("mmproj_gb", 0))
    kv = _estimate_kv_gb(info.get("arch", ""), info.get("extra_flags", []))
    total = weights + mmproj + kv
    return f"{_bucket_to_tier(total)} GB VRAM"


# Model registry — maps HF repo IDs to their GGUF filenames.
# size_hint is built automatically from weights_gb + mmproj_gb + KV-cache
# estimate at module load (see post-loop below).
MODEL_REGISTRY = {
    "kitaniai/Qwen4-35B-A3B-Uncensored-GGUF": {
        "label": "Qwen4 35B A3B Uncensored (Text, Experimental)",
        "gguf_file": "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "hf_revision": "4701ec8c1c1ed131546f1d7614e46fdf4d8f3a76",
        "mmproj_file": None,
        # 33.60 GiB on disk, including a CPU n-gram table (13.11 GiB)
        # and an optional prediction head (0.52 GiB).
        "weights_gb": 19.96, "arch": "qwen4-35b",
        "llama_min_tag": "b12973",
        "llama_runtime_subdir": "qwen4",
        "thinking_style": "qwen",
        "enable_thinking_by_default": False,
        "default_reasoning_effort": "low",
        "default_thinking_budget": 1024,
        "reasoning_efforts": ("low", "high", "xhigh"),
        "reasoning_effort_aliases": {"medium": "high"},
        "enable_thinking_for_prompt_enhancement": True,
        "prompt_enhancement_thinking_budget": 1024,
        "sampling_defaults_thinking": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "min_p": 0.0, "repeat_penalty": 1.0,
            "frequency_penalty": 0.0, "presence_penalty": 0.0,
        },
        "sampling_defaults_nonthinking": {
            "temperature": 0.7, "top_p": 0.80, "top_k": 20,
            "min_p": 0.0, "repeat_penalty": 1.0,
        },
        "extra_flags": [
            "-c", "32768", "-np", "1", "-b", "1024", "-ub", "256",
            "-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            "--lazy-mode", "off", "-ngl", "auto", "--fit-target", "1536",
            "--min-p", "0.0",
        ],
    },
    "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF": {
        "label": "Inkling 2 Mini Q2_K_XL (Experimental)",
        "gguf_file": "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf",
        "mmproj_file": "mmproj-Inkling-2-Mini-BF16.gguf",
        "hf_revision": "f0da1097633dd7c2f5733e4077cff861be122245",
        "weights_gb": 9.79, "mmproj_gb": 0.64, "arch": "inkling2-loop",
        "llama_min_tag": "b12651",
        "thinking_style": "inkling",
        "extra_flags": [
            "-c", "16384", "-np", "1", "-ub", "16", "-fa", "on",
            "--cache-type-k", "q4_0", "--cache-type-v", "q4_0", "--no-op-offload",
        ],
    },
    "prism-ml/Ternary-Bonsai-2.5-27B-GGUF": {
        "label": "Bonsai 2.5 27B Q2 (Experimental)",
        # The upstream runtime supports Q2_0. PTQ1_0/PQ2_0 require PrismML's fork.
        "gguf_file": "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
        "mmproj_file": "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf",
        "hf_revision": "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
        "weights_gb": 7.67, "mmproj_gb": 0.93, "arch": "qwen38-27b",
        "llama_min_tag": "b11556",
        "thinking_style": "qwen",
        "extra_flags": [
            "-c", "16384", "-np", "1", "-fa", "on",
            "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        ],
    },
    "ghost-actual/Inkling-2-Mini-Uncensored-GGUF": {
        "label": "Inkling 2 Mini Uncensored (Experimental)",
        "gguf_file": "Inkling-2-Mini-Uncensored-Q4_K_M.gguf",
        "mmproj_file": "mmproj-Inkling-2-Mini-Uncensored-BF16.gguf",
        "hf_revision": "0bda4a29da46d88be396aa0d1948c0626a9ec313",
        "weights_gb": 16.28, "mmproj_gb": 0.60, "arch": "inkling2-loop",
        "llama_min_tag": "b12651",
        "thinking_style": "inkling",
        "extra_flags": ["-c", "32768", "-np", "1", "-ub", "16", "--no-op-offload"],
    },
    "unsloth/Qwen3.5-2B-GGUF": {
        "label": "Qwen3.5 2B (Fast)",
        "gguf_file": "Qwen3.5-2B-Q4_K_S.gguf",
        "weights_gb": 1.13, "mmproj_gb": 0.0, "arch": "qwen3-2b",
    },
    "unsloth/Qwen3.5-4B-GGUF": {
        "label": "Qwen3.5 4B (Balanced)",
        "gguf_file": "Qwen3.5-4B-UD-Q4_K_XL.gguf",
        "weights_gb": 2.9, "mmproj_gb": 0.0, "arch": "qwen3-4b",
    },
    "mradermacher/Huihui-Qwen3.5-9B-Claude-4.6-Opus-abliterated-i1-GGUF": {
        "label": "Qwen3.5 9B Claude Opus Abliterated Q6_K",
        "gguf_file": "Huihui-Qwen3.5-9B-Claude-4.6-Opus-abliterated.i1-Q6_K.gguf",
        # The weighted/i1 repo omits its projector; use the same model's
        # static-quant sibling, which publishes the Q8_0 multimodal supplement.
        "mmproj_file": "Huihui-Qwen3.5-9B-Claude-4.6-Opus-abliterated.mmproj-Q8_0.gguf",
        "mmproj_repo": "mradermacher/Huihui-Qwen3.5-9B-Claude-4.6-Opus-abliterated-GGUF",
        "mmproj_cache_aliases": ["mmproj-Q8_0.gguf"],
        "weights_gb": 6.85, "mmproj_gb": 0.624, "arch": "qwen3-9b",
        "cache_dir_override": "Huihui-Qwen3.5-9B-Claude-4.6-Opus-abliterated",
        "extra_flags": [
            "-c", "65536",
            "-np", "1",
            "-fa", "on",
            "--cache-type-k", "q4_0",
            "--cache-type-v", "q4_0",
        ],
    },
    "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF": {
        "label": "Qwen3.8 27B Uncensored Q4_K_M (Vision, Deep Thinking)",
        # Q4_K_M is the repository author's recommended llama.cpp quant.
        # Use its no-MTP packaging for now: the target weights/quality are
        # identical, while upstream still has an open native-MTP state-leak
        # report across sequential requests (exactly how Director uses an LLM).
        # At 16.5 GB it leaves enough room on a 24 GB card for the 64K
        # quantized KV cache, recurrent state, vision projector, and runtime
        # buffers. Q5_K_M (19.5 GB) is too close to the edge for that goal.
        "gguf_file": "Qwen3.8-27B-Uncensored-noMTP-Q4_K_M.gguf",
        "mmproj_file": "mmproj-Qwen3.8-27B-Uncensored-F16.gguf",
        "mmproj_cache_aliases": ["Qwen3.8-27B-Uncensored-vision-f16.gguf"],
        "weights_gb": 16.5, "mmproj_gb": 0.928, "arch": "qwen38-27b",
        "thinking_style": "qwen",
        # Qwen3.8's own chat template supports explicit reasoning tiers.
        # Pin the creative path to its strongest tier instead of relying on
        # whatever default a particular llama.cpp build happens to choose.
        "default_reasoning_effort": "xhigh",
        # Qwen3.8 thinks by default. Reserve an answer-independent reasoning
        # allowance for generic calls; Director callers that request a larger
        # budget keep their explicit value. Grammar-constrained JSON calls
        # still force thinking off in generate()/generate_streaming().
        "enable_thinking_by_default": True,
        "default_thinking_budget": 8192,
        # Prompt enhancement is creative prose rather than a machine-readable
        # serialization pass, so let Qwen3.8 reason before writing it. Exact
        # H3 field contracts, JSON schemas, repairs, and polish calls retain
        # their explicit non-thinking routes below.
        "enable_thinking_for_prompt_enhancement": True,
        "prompt_enhancement_thinking_budget": 8192,
        # Official Qwen3.8 thinking-mode sampling. For non-thinking structured
        # work we retain Maestro's pass-specific frequency/presence penalties,
        # but use Qwen's temperature/nucleus/top-k recommendations.
        "sampling_defaults_thinking": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "min_p": 0.0, "repeat_penalty": 1.0,
            "frequency_penalty": 0.0, "presence_penalty": 0.0,
        },
        "sampling_defaults_nonthinking": {
            "temperature": 0.7, "top_p": 0.80, "top_k": 20,
            "min_p": 0.0, "repeat_penalty": 1.0,
        },
        "extra_flags": [
            "-c", "65536",
            "-np", "1",
            "-fa", "on",
            "--cache-type-k", "q4_0",
            "--cache-type-v", "q4_0",
        ],
    },
    "Kujira/Underdog-Saluki-27B-1.0-MTP-Abliterated-GGUF": {
        "label": "Underdog Saluki 27B IQ2-Mix Uncensored (Vision, Thinking)",
        # This repository includes verified MTP draft weights. The feature
        # remains opt-in and is still gated by runtime flag support below.
        "supports_mtp": True,
        "gguf_file": "Underdog-Saluki-27B-1.0-IQ2-mix-MTP-abliterated.gguf",
        "mmproj_file": "mmproj-Underdog-Saluki-27B-1.0-Q8_0.gguf",
        "mmproj_repo": "ConwayResearch/Underdog-Saluki-27B-1.0",
        "weights_gb": 8.34969, "mmproj_gb": 0.629247, "arch": "qwen38-27b",
        "thinking_style": "qwen",
        "default_reasoning_effort": "xhigh",
        "enable_thinking_by_default": True,
        "default_thinking_budget": 8192,
        "enable_thinking_for_prompt_enhancement": True,
        "prompt_enhancement_thinking_budget": 8192,
        "sampling_defaults_thinking": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "min_p": 0.0, "repeat_penalty": 1.0,
            "frequency_penalty": 0.0, "presence_penalty": 1.1,
        },
        "sampling_defaults_nonthinking": {
            "temperature": 0.7, "top_p": 0.80, "top_k": 20,
            "min_p": 0.0, "repeat_penalty": 1.0,
        },
        "extra_flags": [
            "-c", "32768",
            "-np", "1",
            "-fa", "on",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
        ],
    },
    "Youssofal/Qwen3.6-27B-Abliterated-Heretic-Uncensored-GGUF": {
        "label": "Qwen3.6 27B Abliterated Heretic (Uncensored, Vision)",
        "gguf_file": "Qwen3.6-27B-Abliterated-Heretic-Uncensored-Q4_K_M.gguf",
        # The Heretic GGUF repo doesn't ship an mmproj file, but the base
        # Qwen3.6-27B vision architecture is preserved in the abliterated
        # weights — so pull the mmproj from the upstream unsloth GGUF repo.
        "mmproj_file": "mmproj-BF16.gguf",
        "mmproj_repo": "unsloth/Qwen3.6-27B-GGUF",
        "weights_gb": 15.4, "mmproj_gb": 0.87, "arch": "qwen3-27b",
        # Qwen3.6 inherits Qwen3.5's 256k native context. Note: full 256k
        # context is the dominant VRAM cost here — that single -c flag
        # alone allocates ~15 GB of KV cache even with q4_0 quantization.
        "extra_flags": [
            "-c", "262144",
            "-np", "1",
            "-fa", "on",
            "--cache-type-k", "q4_0",
            "--cache-type-v", "q4_0",
        ],
    },
    "Nesuwka/gemma-4-E2B-it-heretic-ara-Q4_K_M-GGUF": {
        "label": "Gemma 4 2B Heretic Uncensored (Vision, Tiny)",
        "gguf_file": "model-q4_k_m.gguf",
        "mmproj_file": "mmproj-gemma-4-E2B-it-BF16.gguf",
        "mmproj_repo": "ggml-org/gemma-4-E2B-it-GGUF",
        "mmproj_cache_aliases": ["mmproj-gemma-4-e2b-it-f16.gguf"],
        "weights_gb": 3.4, "mmproj_gb": 0.987, "arch": "gemma4-2b",
        "thinking_style": "gemma",
        # Gemma 4 was tuned at temp=1.0; running below that leaves it
        # more deterministic than its sweet spot. frequency/presence
        # penalty=0 because Gemma 4 doesn't have the Qwen 3.x repetition-
        # cascade pathology, and the OpenAI-style penalties dampen
        # reasoning-vocabulary diversity in long thinking — observed
        # empirically as shallow Pass 1 thinking compared to LM Studio
        # output (which ships with no penalty by default).
        "sampling_defaults": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 64,
            "frequency_penalty": 0, "presence_penalty": 0,
        },
    },
    "Abhiray/gemma-4-E4B-it-heretic-GGUF": {
        "label": "Gemma 4 4B Heretic Uncensored (Vision, Fast) (Recommended)",
        "gguf_file": "gemma-4-E4B-it-heretic-Q4_K_M.gguf",
        "mmproj_file": "mmproj-F16.gguf",
        "weights_gb": 4.97, "mmproj_gb": 0.92, "arch": "gemma4-4b",
        "thinking_style": "gemma",
        "sampling_defaults": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 64,
            "frequency_penalty": 0, "presence_penalty": 0,
        },
    },
    "SulphurAI/Sulphur-2-base": {
        # Sulphur-2's own uncensored prompt enhancer — a ~9.6B multimodal
        # (text+image) llama.cpp model the checkpoint author trained to prompt
        # the Sulphur-2 LTX-2.3 finetune. Used in raw-passthrough mode (no
        # system prompt) by any gen model that declares
        # prompt_enhancer_model: "SulphurAI/Sulphur-2-base". The GGUFs live in
        # the repo's prompt_enhancer_uncensored/ subfolder (hf_hub_download
        # handles the subfolder path). No `arch` key → the KV size hint is
        # skipped (the base arch isn't published); weights+mmproj still count.
        "label": "Sulphur-2 Uncensored Prompt Enhancer (Vision)",
        "gguf_file": "prompt_enhancer_uncensored/prompt_enhancer_uncensored-q8_0.gguf",
        "mmproj_file": "prompt_enhancer_uncensored/mmproj-prompt_enhancer_uncensored.gguf",
        "weights_gb": 9.79, "mmproj_gb": 0.92,
        "sampling_defaults": {
            "temperature": 0.7, "top_p": 0.9, "top_k": 40,
            "frequency_penalty": 0, "presence_penalty": 0,
        },
    },
    "Jiunsong/supergemma4-26b-uncensored-gguf-v2": {
        "label": "Gemma 4 26B MoE Uncensored (Fast)",
        "gguf_file": "supergemma4-26b-uncensored-fast-v2-Q4_K_M.gguf",
        # No mmproj — the upstream repo doesn't publish one, and the
        # supergemma fine-tune fused the vision adapter back into the
        # base weights. Text-only model.
        "weights_gb": 16.8, "mmproj_gb": 0.0, "arch": "gemma4-26b",
        # Use the embedded jinja template (default behavior — no
        # disable_jinja flag set). Earlier attempts tried forcing
        # `--chat-template gemma` to override what appeared to be a
        # broken "Neutral" embedded template, but that produced a
        # near-empty 3-token prompt at runtime — llama-server's gemma
        # template either isn't recognized in this build or doesn't
        # round-trip OpenAI-format messages correctly. The embedded
        # template is fine; the original failure was missing
        # repeat_penalty (below) AND no thinking budget allocation.
        #
        # `thinking_style: "gemma_prefix"` — the SuperGemma fine-tune's
        # embedded "Neutral" chat template doesn't honor
        # chat_template_kwargs.enable_thinking. Verified empirically:
        # with thinking_style="gemma" (kwarg-based activation), the
        # streaming finalizer reported `reasoning_content: 0 chars,
        # gemma_inline_thinking: 0 chars` despite the kwarg being sent.
        # The model just generated 29,521 chars of raw content that
        # eventually degraded into Unicode garbage.
        #
        # This is still a Gemma 4 variant — same trained-in thinking
        # activation token (`<|think|>`) as the Heretic / Abliterated
        # fine-tunes whose templates DO honor the kwarg. The
        # `gemma_prefix` style reproduces what the kwarg-aware path
        # would have done: injects the literal `<|think|>` at the top
        # of the system prompt. llama.cpp's tokenizer recognizes it as
        # the model's special activation token regardless of whether
        # the string came from the chat template's emission or from
        # raw system-prompt text.
        #
        # If a future fine-tune of this model fixes the template to
        # honor enable_thinking, flip back to thinking_style="gemma".
        "thinking_style": "gemma_prefix",
        #
        # Sampling: escalated past LM Studio's defaults because
        # Director Pass 1 in Music Video mode sends a 5-10k token
        # prompt (rules + audio analysis + structured JSON ask) that
        # most chat-app interactions never approach. LM Studio's
        # baseline `repeat_penalty: 1.1` over a 64-token window was
        # enough for classification (200-token prompts) but Pass 1
        # still collapsed into single-suffix repetition like
        # "ness ness ness ness..." — a common BPE token the model
        # locks onto when the long prompt overwhelms attention.
        #
        # Stack:
        #   - temperature: 0.7 (down from 0.8) — less random sampling
        #     starves the cascade of variation that lets it rebuild
        #     after the penalty knocks it down
        #   - top_p: 0.92 (down from 0.95) — tighter nucleus
        #   - top_k: 40, min_p: 0.05 — LM Studio standard
        #   - repeat_penalty: 1.15 (up from 1.1) — stronger logit
        #     divisor against repeated tokens
        #   - repeat_last_n: 256 (default is 64) — wider penalty
        #     window protects against word-spaced repetition that
        #     can build up across multi-sentence stretches
        #   - frequency_penalty: 0.1 — OpenAI-style accumulating
        #     penalty as belt-and-suspenders against the same token
        #     surviving the repeat_penalty hit
        #   - presence_penalty: 0.1 — diversity nudge
        #
        # These are more aggressive than LM Studio's defaults, which
        # is fine: LM Studio's default user is doing chat, not
        # 8k-token Director planning. We're paying for the larger
        # prompt with tighter sampling.
        "sampling_defaults": {
            "temperature": 0.7, "top_p": 0.92, "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.15,
            "repeat_last_n": 256,
            "frequency_penalty": 0.1, "presence_penalty": 0.1,
        },
        # 26B-A4B MoE: 26B total params on disk (16.8 GB at Q4_K_M),
        # but only ~4B active per token thanks to the mixture-of-
        # experts routing → generation speed closer to a 4B model
        # despite the bigger weight footprint and 26B-scale quality.
        #
        # KV cache: q8_0 instead of q4_0. MoE attention is more
        # sensitive to cache lossy-ness because routing decisions are
        # amplified through the small active expert subset.
        #
        # Context: 32k. Director Mode screenplay generation rarely
        # needs more, and the lower ceiling offsets the q8_0 memory
        # bump so VRAM stays comparable to the 31B Abliterated entry.
        "extra_flags": [
            "-c", "32768",
            "-np", "1",
            "-fa", "on",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
        ],
    },
    "paperscarecrow/Gemma-4-31B-it-abliterated-gguf": {
        "label": "Gemma 4 31B Abliterated Q4_K_M (Vision)",
        "gguf_file": "gemma-4-31b-abliterated-Q4_K_M.gguf",
        "mmproj_file": "mmproj-gemma-4-31B-it-BF16.gguf",
        "mmproj_repo": "ggml-org/gemma-4-31B-it-GGUF",  # mmproj from official repo
        "mmproj_cache_aliases": ["mmproj-gemma-4-31B-it-f16.gguf"],
        "weights_gb": 17.4, "mmproj_gb": 1.2, "arch": "gemma4-27b",
        "thinking_style": "gemma",
        "sampling_defaults": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 64,
            "frequency_penalty": 0, "presence_penalty": 0,
        },
        "extra_flags": [
            "-c", "65536",
            "-np", "1",
            "-fa", "on",
            "--cache-type-k", "q4_0",
            "--cache-type-v", "q4_0",
        ],
    },
    "mradermacher/gemma-4-12B-it-abliterated-uncensored-i1-GGUF": {
        # EXPERIMENTAL — not recommended for Director yet. It loads and runs, but
        # on the structured Director pipeline it under-writes Pass 1 (~4.5k chars
        # vs the 4B's ~10.6k on an identical 5-min prompt) and loops on Pass 2
        # JSON (~96k chars -> failed fallback) even with low temp + strong repeat
        # penalties. Root cause is model/architecture, NOT sampling (three sampling
        # passes did not fix it): gemma4_unified support in llama.cpp is brand-new
        # (PR #24118, 2026-06-04) and this is an abliterated build, which erodes
        # long-form structured coherence. Kept selectable; revisit when llama.cpp's
        # unified support matures. For Director use the 4B / 26B / 31B entries.
        "label": "Gemma 4 12B Abliterated (Text, Experimental)",
        "gguf_file": "gemma-4-12B-it-abliterated-uncensored.i1-Q4_K_M.gguf",
        # Encoder-free "gemma4_unified" architecture: its multimodal projector
        # ships in the new `gemma4uv` format (NOT a standard mmproj-*.gguf), and
        # llama.cpp's unified vision/audio support is brand-new (PR #24118,
        # 2026-06-04). Registered TEXT-ONLY for now (no mmproj).
        # IMPORTANT: requires a llama-server build from AFTER 2026-06-04 — older
        # builds cannot load gemma4_unified at all and will fail at load time.
        "weights_gb": 7.5, "mmproj_gb": 0.0, "arch": "gemma4-12b",
        # Template (verified from the GGUF) honors enable_thinking and activates
        # with <|think|>; Maestro already sends the kwarg + launches with --jinja,
        # so "gemma" (kwarg) activation is correct here — do NOT switch to
        # gemma_prefix (this template emits an empty <|channel>thought<channel|>
        # when thinking is off, which would fight a manually-injected token).
        "thinking_style": "gemma",
        # Repeat-loop fix — COMPLEMENT the caller, don't clobber it.
        # registry sampling_defaults OVERRIDE per-call values (see
        # _apply_sampling_defaults), and the Director passes are tuned per pass:
        # Pass 2 (_call_llm_json) NEEDS low temp 0.7 + frequency_penalty 0.3 to
        # keep structured JSON from looping. An earlier version set temperature
        # 1.0 + frequency_penalty 0.1 here, which overrode that and produced a
        # 122K-char JSON repeat loop; freq/presence penalties ALSO shrink
        # Gemma's reasoning depth (shallow thinking on Pass 1). So set ONLY
        # llama-native anti-loop (repeat_penalty + min_p) that adds on top of
        # whatever each pass requests, plus Google's top_p/top_k. Deliberately
        # NO temperature / frequency_penalty / presence_penalty so each pass
        # keeps its own tuned values.
        "sampling_defaults": {
            "top_p": 0.95, "top_k": 64,
            "min_p": 0.05,
            "repeat_penalty": 1.15,
            "repeat_last_n": 256,
        },
    },
}

# Both local Qwen4 runtimes use the same writing and bounded reasoning defaults.
# The WanGP entries provision split weights and use their own 64K worker.
_qwen4_writer_options = {
    key: value
    for key, value in MODEL_REGISTRY["kitaniai/Qwen4-35B-A3B-Uncensored-GGUF"].items()
    if key.startswith(("thinking_", "enable_thinking", "default_reasoning", "default_thinking",
                       "reasoning_effort", "prompt_enhancement_thinking", "sampling_defaults"))
}
MODEL_REGISTRY.update({
    qwen4_wangp.AUTO_ID: {
        **_qwen4_writer_options,
        "label": "Qwen4 35B A3B — WanGP Auto (Experimental)",
        "size_hint": "NVIDIA 8 GB+",
        "supports_mtp": True,
        "cuda_only": True,
    },
    qwen4_wangp.LOW_VRAM_ID: {
        **_qwen4_writer_options,
        "label": "Qwen4 35B A3B — WanGP Low VRAM (Experimental)",
        "size_hint": "NVIDIA 8 GB+ · IQ2_XS",
        "cuda_only": True,
    },
})


# Build size_hint strings once at module load. Re-runs if you `import importlib;
# importlib.reload(llm_service)` after editing the registry.
for _repo_id, _info in MODEL_REGISTRY.items():
    _info["size_hint"] = _build_size_hint(_info)


# ── Curated public model catalog ────────────────────────────────────
# The local models that appear in the LLM picker, in this order. Any other
# MODEL_REGISTRY entry stays loadable by id but is HIDDEN from the dropdown:
# this covers functional-only entries (e.g. the Sulphur-2 dedicated prompt
# enhancer, referenced by gen models via prompt_enhancer_model) and
# deprecated / experimental variants. A repo id listed here that isn't
# currently in the registry is simply skipped.
_PUBLIC_MODEL_ORDER = [
    "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF",
    "Kujira/Underdog-Saluki-27B-1.0-MTP-Abliterated-GGUF",
    "kitaniai/Qwen4-35B-A3B-Uncensored-GGUF",
    qwen4_wangp.AUTO_ID,
    qwen4_wangp.LOW_VRAM_ID,
    "Youssofal/Qwen3.6-27B-Abliterated-Heretic-Uncensored-GGUF",
    "Nesuwka/gemma-4-E2B-it-heretic-ara-Q4_K_M-GGUF",
    "Abhiray/gemma-4-E4B-it-heretic-GGUF",                         # default (Recommended)
    "Jiunsong/supergemma4-26b-uncensored-gguf-v2",
    "paperscarecrow/Gemma-4-31B-it-abliterated-gguf",
    "ghost-actual/Inkling-2-Mini-Uncensored-GGUF",
    "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
    "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
]


def _openai_compatible_server_url(provider: str, remote_url: str) -> str:
    """Resolve URLs consistently for model discovery and inference."""
    url = str(remote_url or "").strip().rstrip("/")
    if not url:
        if provider == "openai":
            return "https://api.openai.com"
        raise ValueError("Enter a server URL for the Remote LLM provider in Settings.")
    try:
        parsed = urlparse(url)
        valid = (
            parsed.scheme in {"http", "https"} and parsed.hostname
            and not (parsed.username or parsed.password or parsed.query or parsed.fragment)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Enter a valid HTTP or HTTPS server URL without credentials.")
    return url.removesuffix("/v1")


def provider_base_url(provider: str, settings: dict) -> str:
    if provider == "openai":
        return settings.get("llm_openai_base_url", "") or (
            settings.get("llm_remote_url", "")
            if "llm_openai_base_url" not in settings and settings.get("llm_provider") == "openai"
            else ""
        )
    return settings.get("llm_remote_url", "") if provider == "remote" else ""


def provider_model_id(provider: str, settings: dict) -> str:
    saved = settings.get("llm_model_ids")
    saved = saved if isinstance(saved, dict) else {}
    if provider == settings.get("llm_provider", "local"):
        model = settings.get("llm_model_id")
        if model and (provider == "local" or model not in MODEL_REGISTRY or saved.get(provider) == model):
            return model
    return saved.get(provider) or (DEFAULT_HF_REPO if provider == "local" else "")


def get_available_models(provider: str = "local", remote_url: str = "", api_key: str = "") -> list:
    """Return list of available LLM model options for the UI.

    For local provider, returns the curated built-in catalog
    (_PUBLIC_MODEL_ORDER). For remote/openai, queries the server's
    /v1/models endpoint. For anthropic, returns a curated Claude list.
    """
    local_models = [
        {
            "id": repo_id,
            "label": MODEL_REGISTRY[repo_id]["label"],
            "size_hint": MODEL_REGISTRY[repo_id]["size_hint"],
            "provider": "local",
            "supports_mtp": MODEL_REGISTRY[repo_id].get("supports_mtp") is True,
            "cuda_only": MODEL_REGISTRY[repo_id].get("cuda_only") is True,
        }
        for repo_id in _PUBLIC_MODEL_ORDER
        if repo_id in MODEL_REGISTRY
    ]

    remote_models: list[dict] = []

    # Query remote OpenAI-compatible server (LM Studio, etc.)
    if (provider == "remote" and remote_url) or (provider == "openai" and api_key):
        try:
            headers = {}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            url = _openai_compatible_server_url(provider, remote_url)
            resp = requests.get(f"{url}/v1/models", headers=headers, timeout=10)
            if resp.ok:
                data = resp.json()
                for m in data.get("data", []):
                    mid = m.get("id", "")
                    if mid:
                        remote_models.append({
                            "id": mid,
                            "label": f"{mid} (Remote)" if provider == "remote" else f"{mid} (OpenAI)",
                            "size_hint": provider,
                            "provider": provider,
                        })
        except Exception as e:
            print(f"[LLM] Failed to query {provider} models ({type(e).__name__})")

    # Anthropic models (curated list — no /models endpoint)
    if provider == "anthropic" and api_key:
        remote_models.extend([
            {"id": "claude-sonnet-4-6", "label": "Claude Sonnet 4.6", "size_hint": "anthropic", "provider": "anthropic"},
            {"id": "claude-haiku-4-5-20251001", "label": "Claude Haiku 4.5", "size_hint": "anthropic", "provider": "anthropic"},
        ])

    return local_models + remote_models


def local_model_device(model_id: str, device: str) -> str:
    return "cuda" if MODEL_REGISTRY.get(model_id, {}).get("cuda_only") else device


def _find_free_port() -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get_model_dir() -> str:
    d = os.environ.get("MAESTRO_LLM_CACHE", DEFAULT_CACHE_DIR)
    os.makedirs(d, exist_ok=True)
    return d


PROVIDER_API_KEY_SETTING = {
    "remote": "llm_remote_api_key",
    "openai": "openai_api_key",
    "anthropic": "anthropic_api_key",
}


def provider_api_key(provider: str, services: dict) -> str:
    """Return only the credential owned by the selected LLM provider."""

    setting = PROVIDER_API_KEY_SETTING.get(str(provider or "").lower())
    if not setting or not isinstance(services, dict):
        return ""
    return str(services.get(setting, "") or "")


_REPORTED_DROPPED_FIELDS: set[tuple[str, tuple[str, ...]]] = set()

_OPENAI_CHAT_FIELDS = frozenset({
    "messages",
    "model",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "n",
    "stream",
    "stream_options",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "seed",
    "response_format",
    "reasoning_effort",
    "tools",
    "tool_choice",
    "user",
})


def _openai_structured_response_format(json_schema: Optional[dict]) -> Optional[dict]:
    """Build the OpenAI-compatible strict format for supported object schemas."""

    if not isinstance(json_schema, dict) or json_schema.get("type") != "object":
        return None
    schema = copy.deepcopy(json_schema)

    def compatible(node: object) -> bool:
        if isinstance(node, dict):
            node.pop("uniqueItems", None)
            node_type = node.get("type")
            if node_type == "object" or (
                isinstance(node_type, list) and "object" in node_type
            ):
                properties = node.get("properties", {})
                if not isinstance(properties, dict):
                    return False
                required = node.get("required", [])
                if (
                    not isinstance(required, list)
                    or set(required) != set(properties)
                    or node.get("additionalProperties") is not False
                ):
                    return False
            return all(compatible(value) for value in node.values())
        if isinstance(node, list):
            return all(compatible(value) for value in node)
        return True

    if not compatible(schema):
        return None
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "maestro_response",
            "strict": True,
            "schema": schema,
        },
    }


def _remote_is_loopback_llamacpp() -> bool:
    """A "remote" endpoint on 127.0.0.1/localhost is the
    user's own llama.cpp server behind llama-swap (Bonsai). Treat it like Maestro's built-in
    llama-server: keep llama.cpp fields (chat_template_kwargs/enable_thinking) and send native
    JSON-schema grammar, instead of the stripped OpenAI-gateway form."""
    if _provider != "remote":
        return False
    try:
        host = (urlparse(str(_remote_url or "")).hostname or "").lower()
    except (TypeError, ValueError):
        return False
    return host in ("127.0.0.1", "localhost", "::1")


def _finalize_payload(payload: dict) -> dict:
    """Translate Maestro's llama.cpp request into OpenAI-compatible form.

    Local llama-server accepts additional sampler controls and serves only one
    model, so its native payload remains untouched. Hosted and third-party
    OpenAI-compatible gateways usually require ``model`` and often reject
    llama.cpp-only fields such as ``cache_prompt`` and ``min_p``.
    """

    if _provider not in ("remote", "openai"):
        return record_payload(payload, model_id=_model_id, command=getattr(_process, "args", None))
    if _remote_is_loopback_llamacpp():   # llama-swap needs "model"; keep llama.cpp fields
        prepared = dict(payload)
        prepared["model"] = _model_id
        return record_payload(prepared, model_id=_model_id)
    try:
        endpoint_host = (urlparse(str(_remote_url or "")).hostname or "").lower()
    except (TypeError, ValueError):
        endpoint_host = ""
    provider_unsupported_fields = set()
    if (
        endpoint_host == "generativelanguage.googleapis.com"
        or endpoint_host == "aiplatform.googleapis.com"
        or endpoint_host.endswith(".aiplatform.googleapis.com")
    ):
        # Google's OpenAI-compatible Gemini endpoint does not accept these
        # optional OpenAI sampler fields. Keep them for other compatible
        # endpoints, which may support the controls.
        provider_unsupported_fields.update(
            ("frequency_penalty", "presence_penalty")
        )
    prepared = {
        key: value
        for key, value in payload.items()
        if key in _OPENAI_CHAT_FIELDS and key not in provider_unsupported_fields
    }
    dropped = sorted(set(payload) - set(prepared))
    # Every request is built for local llama-server first, so the same
    # fields are removed on every hosted call. Report each set once per
    # session; repeating it on every call reads like a recurring failure.
    report_key = (_provider, tuple(dropped))
    if dropped and report_key not in _REPORTED_DROPPED_FIELDS:
        _REPORTED_DROPPED_FIELDS.add(report_key)
        print(
            f"[LLM] Dropped {len(dropped)} request field(s) not accepted "
            f"by provider={_provider}: {', '.join(dropped)} "
            "(expected; shown once per session)"
        )
    prepared["model"] = _model_id
    return record_payload(prepared, model_id=_model_id)


def _server_url() -> str:
    if _provider in ("remote", "openai"):
        return _openai_compatible_server_url(_provider, _remote_url)
    return f"http://127.0.0.1:{_server_port}"


def _api_headers() -> dict:
    """Build headers for API calls (adds auth for remote providers)."""
    headers = {"Content-Type": "application/json"}
    if _provider in ("remote", "openai", "anthropic") and _api_key:
        if _provider == "anthropic":
            headers["x-api-key"] = _api_key
            headers["anthropic-version"] = "2023-06-01"
        else:
            headers["Authorization"] = f"Bearer {_api_key}"
    return headers


def _active_registry_entry() -> dict:
    """Return the MODEL_REGISTRY entry for the currently loaded model, or {}."""
    return MODEL_REGISTRY.get(_model_id, {})


def _apply_model_defaults(
    temperature: float,
    top_p: float,
    payload: dict,
    enable_thinking: Optional[bool] = None,
) -> tuple[float, float]:
    """Apply per-model sampling defaults from the registry.

    Registry values WIN over caller values for any field the registry
    specifies. Rationale: caller values are pass-level heuristics (e.g.
    Pass 1 sends temperature=0.8 + frequency_penalty=0.15 because that
    works well for Qwen and is the historical default) but registry
    values are model-tuned (Gemma 4 was tuned at 1.0; the freq penalty
    that protects Qwen 3.x from repetition cascades shrinks Gemma's
    reasoning-vocabulary diversity and produces shallow thinking output).

    A model may additionally provide `sampling_defaults_thinking` and
    `sampling_defaults_nonthinking`. An explicit `enable_thinking=False`
    selects the latter; otherwise the model's default-thinking path selects
    the former. Mode-specific values override the common defaults.

    Models with no sampling-default entries pass through unchanged — the
    caller's values stay. So adding registry tuning for one model never
    affects others.

    Returns adjusted (temperature, top_p) and mutates payload with
    top_k / frequency_penalty / presence_penalty when present.
    """
    entry = _active_registry_entry()
    defaults = dict(entry.get("sampling_defaults", {}))
    mode_key = (
        "sampling_defaults_nonthinking"
        if enable_thinking is False
        else "sampling_defaults_thinking"
    )
    defaults.update(entry.get(mode_key, {}))
    if not defaults:
        return temperature, top_p
    from services.llm_sampling import caller_sampling_enabled
    override_sampling = caller_sampling_enabled()
    if "temperature" in defaults and not override_sampling:
        temperature = defaults["temperature"]
    if "top_p" in defaults and not override_sampling:
        top_p = defaults["top_p"]
    if "top_k" in defaults:
        payload["top_k"] = defaults["top_k"]
    # Penalty overrides — `0` is a valid value (means "explicitly off")
    # so we use `in defaults` rather than truthiness checks here. Caller's
    # frequency_penalty / presence_penalty (set later in generate_streaming)
    # need to be cleared if registry says off; otherwise they'd stick.
    if "frequency_penalty" in defaults:
        fp = defaults["frequency_penalty"]
        if fp > 0:
            payload["frequency_penalty"] = fp
        else:
            payload.pop("frequency_penalty", None)
    if "presence_penalty" in defaults:
        pp = defaults["presence_penalty"]
        if pp > 0:
            payload["presence_penalty"] = pp
        else:
            payload.pop("presence_penalty", None)
    # llama.cpp-native sampling parameters (forwarded by llama-server's
    # OpenAI-compatible endpoint as request extensions). These are NOT
    # standard OpenAI fields but llama-server passes them through to the
    # sampler. Necessary for models that need llama.cpp-native repetition
    # control rather than the weaker OpenAI-style presence/frequency
    # penalties — e.g. MoE Gemma fine-tunes that LM Studio handles via
    # its default `repeat_penalty: 1.1` + `min_p: 0.05` config.
    if "repeat_penalty" in defaults:
        rp = defaults["repeat_penalty"]
        if rp and rp != 1.0:
            payload["repeat_penalty"] = rp
        else:
            payload.pop("repeat_penalty", None)
    if "repeat_last_n" in defaults:
        # Width of the recent-tokens window that repeat_penalty applies
        # to. Default in llama.cpp is 64. Wider windows protect against
        # word-spaced repetition (where the model emits "X foo X bar X
        # baz" — within 64 tokens the repeated X stays inside the window
        # and gets penalized; widen to 256+ for protection against
        # paragraph-scale repetition).
        rln = defaults["repeat_last_n"]
        if rln and rln > 0:
            payload["repeat_last_n"] = rln
        else:
            payload.pop("repeat_last_n", None)
    if "min_p" in defaults:
        mp = defaults["min_p"]
        if mp and mp > 0:
            payload["min_p"] = mp
        else:
            payload.pop("min_p", None)
    return temperature, top_p


def _prepare_thinking(system_prompt: str, enable_thinking: Optional[bool], thinking_budget: int) -> tuple[str, Optional[bool], int]:
    """Handle model-specific thinking mode activation.

    Gemma 4 (incl. Heretic / abliterated fine-tunes): activate thinking
    by passing `enable_thinking=True` via `chat_template_kwargs`. The
    chat template embedded in the Heretic GGUF emits the literal
    `<|think|>` directive at the top of the system turn when this kwarg
    is true (verified by inspecting tokenizer.chat_template — it has an
    explicit `{%- if enable_thinking -%}{{- '<|think|>' -}}{%- endif -%}`
    block). Once activated, the model emits its reasoning inline as
    `<|channel>thought\\n...<channel|>` and switches to its actual
    answer after the closing marker.

    Do NOT inject `<|think|>` into the system message text WHEN THE
    CHAT TEMPLATE ALREADY EMITS IT — for Heretic/Abliterated fine-tunes
    whose templates honor enable_thinking, manual injection is
    redundant and risks double-tokenization. For fine-tunes whose
    templates ignore the kwarg entirely (e.g. SuperGemma's "Neutral"
    template), see the separate `gemma_prefix` style below — that path
    relies on llama.cpp's tokenizer recognizing the special token even
    when it appears in raw system-prompt text rather than from the
    chat template's emission.

    Qwen 3.x: same `enable_thinking` kwarg path. The Qwen chat template
    inserts `<think>` automatically when the kwarg is true.

    Returns (system_prompt, enable_thinking, thinking_budget).
    """
    entry = _active_registry_entry()
    # Force-off wins over everything else (caller's explicit value AND any
    # thinking_style setting). Used for models that auto-activate thinking
    # mode regardless of chat_template_kwargs — Gemma 4 fine-tunes are the
    # known offender. The model burns the entire max_new_tokens budget on
    # internal reasoning, stuffs the reasoning into `reasoning_content`,
    # and returns empty `content`. The result is a successful HTTP 200
    # with no useful output for the pipeline. Set `disable_thinking: True`
    # in the registry entry to suppress this — propagates as
    # enable_thinking=False to the chat template kwargs, and the
    # companion stop-tokens injection in generate() / generate_streaming()
    # catches any chat templates that ignore the kwarg.
    if entry.get("disable_thinking", False):
        return system_prompt, False, 0
    style = entry.get("thinking_style", "qwen")
    if style == "gemma":
        # Honor explicit opt-out from caller.
        if enable_thinking is False:
            return system_prompt, False, 0
        if thinking_budget <= 0:
            thinking_budget = 2048
        enable_thinking = True
        # Strip any leftover literal `<|think|>` prefix from previous
        # versions of this function — the chat template will inject the
        # real special-tokenized version. Leaving the literal text in
        # would result in the prefix appearing twice (once tokenized, once
        # as plain characters), which can confuse the model.
        stripped = system_prompt.lstrip()
        if stripped.startswith("<|think|>"):
            system_prompt = stripped[len("<|think|>"):].lstrip("\n")
    elif style == "gemma_prefix":
        # For Gemma 4 fine-tunes whose embedded chat template doesn't
        # honor chat_template_kwargs.enable_thinking — symptom: both
        # "gemma" and "qwen" styles produce 0 chars of reasoning_content
        # because the kwarg never reaches the model.
        #
        # Strategy: inject the canonical Gemma 4 thinking-activation
        # token literally at the top of the system prompt. The base
        # Gemma 4 chat templates do exactly the same thing when the
        # enable_thinking kwarg is honored — they emit the string
        # `<|think|>` at the top of the system turn — so injecting it
        # ourselves reproduces what the kwarg-aware path would have
        # done. llama.cpp's tokenizer recognizes `<|think|>` as a
        # special token from the model's added_tokens, and tokenizes
        # the injected text the same way regardless of whether it
        # came from a chat template or raw user text.
        #
        # The earlier "DO NOT inject <|think|>" comment in this file
        # was based on testing against the Heretic fine-tune, where
        # the kwarg already worked and manual injection was redundant
        # + risked double-tokenization. For models where the kwarg
        # doesn't work at all (SuperGemma's "Neutral" template), this
        # is the right and only option.
        #
        # Honor explicit opt-out from caller.
        if enable_thinking is False:
            return system_prompt, False, 0
        # Return None for enable_thinking — the calling code (generate /
        # generate_streaming) only includes the kwarg in the payload when
        # `enable_thinking is not None`. Returning False here would send
        # `enable_thinking: False` to the chat template, which on any
        # template that DOES honor the kwarg would EXPLICITLY DISABLE
        # thinking — actively fighting our `<|think|>` prefix injection.
        # Returning None skips the kwarg entirely, letting the literal
        # token activation be the sole signal.
        enable_thinking = None
        if thinking_budget <= 0:
            # Empirical sizing for SuperGemma-style verbose thinkers:
            # at 4096 the classification call (caller max_new_tokens=400)
            # produced 14,598 chars (~3650 tokens) of reasoning_content
            # and hit max_tokens still mid-thought — never reached the
            # closing `<channel|>` marker, parser put everything into
            # reasoning_content, content came back empty. Bumping the
            # default to 12288 gives the model room to wrap its
            # reasoning AND emit the final answer; if a future caller
            # needs more, it can override explicitly.
            #
            # Why so much higher than the "gemma" style's 2048 default:
            #   - "gemma" path uses framework-level activation; thinking
            #     streams via the separate `reasoning_content` channel
            #     and doesn't compete with the content for max_tokens.
            #   - "gemma_prefix" path uses inline activation; thinking
            #     and content share one max_tokens budget, so the
            #     budget must cover BOTH.
            #   - SuperGemma in particular is more verbose than the
            #     Heretic variants — observed 3500+ tokens for what
            #     should be a short classification task.
            thinking_budget = 12288
        # Avoid double-prefixing if the activator is already present
        # (e.g. a previous pass injected it, or the caller did manually).
        stripped = system_prompt.lstrip()
        if not stripped.startswith("<|think|>"):
            system_prompt = "<|think|>\n" + system_prompt
    elif style == "qwen":
        # Use the writer profile unless a caller requests a thinking budget.
        if enable_thinking is None and "enable_thinking_by_default" in entry:
            enable_thinking = entry["enable_thinking_by_default"] or thinking_budget > 0
        if enable_thinking is False:
            return system_prompt, False, 0
        if thinking_budget <= 0:
            try:
                thinking_budget = max(0, int(entry.get("default_thinking_budget", 0)))
            except (TypeError, ValueError):
                thinking_budget = 0
    return system_prompt, enable_thinking, thinking_budget


_QWEN_REASONING_EFFORTS = frozenset({"low", "medium", "xhigh"})


def _apply_reasoning_controls(
    payload: dict,
    *,
    enable_thinking: Optional[bool],
    thinking_budget: int,
    reasoning_effort: Optional[str] = None,
) -> Optional[str]:
    """Apply per-request thinking controls and return the resolved effort.

    ``reasoning_effort`` selects how thoroughly Qwen3.8 reasons. The
    separate ``thinking_budget_tokens`` llama.cpp extension is a hard
    per-request ceiling; Maestro's existing ``max_tokens`` allowance remains
    large enough to hold both the reasoning and the requested answer.

    Structured-output callers pass ``enable_thinking=False``. Inkling's
    template receives its zero-effort tier, while Qwen gets no tier or budget.
    """

    template_kwargs = dict(payload.get("chat_template_kwargs") or {})
    if enable_thinking is not None:
        payload["enable_thinking"] = bool(enable_thinking)
        template_kwargs["enable_thinking"] = bool(enable_thinking)

    entry = _active_registry_entry()
    resolved_effort: Optional[str] = None
    if _provider == "local" and entry.get("thinking_style") == "inkling":
        resolved_effort = (reasoning_effort or "medium") if enable_thinking else "none"
        payload["reasoning_effort"] = resolved_effort
        template_kwargs["reasoning_effort"] = resolved_effort
        if enable_thinking and thinking_budget > 0:
            payload["thinking_budget_tokens"] = int(thinking_budget)
        elif "max_tokens" in payload:
            # Inkling may still reason at effort zero. Reserving space lets
            # short structured answers finish without forcing empty thoughts.
            payload["max_tokens"] += 192
    if enable_thinking is True and entry.get("thinking_style", "qwen") == "qwen":
        resolved_effort = str(
            reasoning_effort or entry.get("default_reasoning_effort") or ""
        ).strip().lower() or None
        resolved_effort = entry.get("reasoning_effort_aliases", {}).get(resolved_effort, resolved_effort)
        allowed_efforts = entry.get("reasoning_efforts", _QWEN_REASONING_EFFORTS)
        if resolved_effort and resolved_effort not in allowed_efforts:
            raise ValueError(
                "Unsupported Qwen reasoning effort "
                f"{resolved_effort!r}; expected one of {', '.join(sorted(allowed_efforts))}."
            )
        if resolved_effort:
            # llama.cpp accepts the OpenAI-style top-level field, while the
            # Qwen model card documents the same value as a chat-template
            # kwarg. Sending both makes the intent explicit across runtimes.
            payload["reasoning_effort"] = resolved_effort
            template_kwargs["reasoning_effort"] = resolved_effort
        if _provider == "local" and thinking_budget > 0:
            # Supported by current Maestro llama.cpp builds when no global
            # --reasoning-budget override is supplied.
            payload["thinking_budget_tokens"] = int(thinking_budget)

    if template_kwargs:
        payload["chat_template_kwargs"] = template_kwargs
    return resolved_effort


def _metric_int(value) -> Optional[int]:
    """Return a non-negative integer metric, or None when unavailable."""

    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _count_local_tokens(text: str) -> Optional[int]:
    """Count text with the loaded local model tokenizer for diagnostics."""

    if _provider != "local" or not text:
        return 0 if not text else None
    try:
        response = requests.post(
            f"{_server_url()}/tokenize",
            json={
                "content": text,
                "add_special": False,
                "parse_special": True,
            },
            headers=_api_headers(),
            timeout=(5, 30),
        )
        response.raise_for_status()
        tokens = response.json().get("tokens")
        return len(tokens) if isinstance(tokens, list) else None
    except Exception as exc:
        print(f"[LLM] Token telemetry unavailable: {exc}")
        return None


def _build_generation_metrics(
    *,
    usage: Optional[dict],
    timings: Optional[dict],
    finish_reason,
    reasoning_text: str,
    answer_text: str,
    resolved_effort: Optional[str],
    thinking_budget: int,
    max_new_tokens: int,
    total_tokens: int,
) -> dict:
    """Normalize completion diagnostics from streaming and non-streaming APIs."""

    usage = usage if isinstance(usage, dict) else {}
    timings = timings if isinstance(timings, dict) else {}
    prompt_tokens = _metric_int(usage.get("prompt_tokens"))
    completion_tokens = _metric_int(usage.get("completion_tokens"))
    if prompt_tokens is None:
        prompt_tokens = _metric_int(timings.get("prompt_n"))
    if completion_tokens is None:
        completion_tokens = _metric_int(timings.get("predicted_n"))

    details = usage.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    reasoning_tokens = _metric_int(details.get("reasoning_tokens"))
    if reasoning_tokens is None and reasoning_text:
        reasoning_tokens = _count_local_tokens(reasoning_text)
    elif reasoning_tokens is None and resolved_effort is None:
        reasoning_tokens = 0

    answer_tokens = None
    if completion_tokens is not None and reasoning_tokens is not None:
        answer_tokens = max(0, completion_tokens - reasoning_tokens)
    elif answer_text:
        answer_tokens = _count_local_tokens(answer_text)

    finish = str(finish_reason or "unknown")
    return {
        "model_id": _model_id,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": answer_tokens,
        "finish_reason": finish,
        "truncated": finish.lower() in {"length", "max_tokens", "token_limit"},
        "reasoning_effort": resolved_effort,
        "thinking_budget_tokens": int(thinking_budget or 0),
        "requested_answer_tokens": int(max_new_tokens),
        "request_max_tokens": int(total_tokens),
    }


def _log_generation_metrics(metrics: dict) -> None:
    """Emit one compact, useful line instead of opaque reasoning chatter."""

    record_metrics(metrics)

    reasoning = metrics.get("reasoning_tokens")
    answer = metrics.get("answer_tokens")
    effort = metrics.get("reasoning_effort") or "off/default"
    print(
        "[LLM] Completion telemetry: "
        f"reasoning={reasoning if reasoning is not None else '?'} tokens, "
        f"answer={answer if answer is not None else '?'} tokens, "
        f"effort={effort}, budget={metrics.get('thinking_budget_tokens', 0)}, "
        f"finish={metrics.get('finish_reason', 'unknown')}"
    )


def is_loaded() -> bool:
    if _provider in ("remote", "openai", "anthropic"):
        return bool(_model_id)
    return _process is not None and _process.poll() is None


def get_status() -> dict:
    loaded = is_loaded()
    return {
        "loaded": loaded,
        "model_id": _model_id or None,
        "device": _device if loaded else None,
        "provider": _provider,
        "mtp_acceleration": bool(loaded and _mtp_acceleration),
        "vision": bool(loaded and _vision_available),
        **(_runtime_details if loaded and _provider == "local" else {}),
    }


def _download_gguf(repo_id: str, filename: str, cache_dir: str, *, revision=None) -> str:
    """Download a GGUF file from HuggingFace and return the local path."""
    local_path = os.path.join(cache_dir, filename)
    if os.path.isfile(local_path):
        print(f"[LLM] GGUF file already cached: {local_path}")
        return local_path

    print(f"[LLM] Downloading {filename} from {repo_id}...")
    from huggingface_hub import hf_hub_download
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=cache_dir,
        revision=revision,
    )
    print(f"[LLM] Downloaded to: {downloaded}")
    return downloaded


def _resolve_mmproj(repo_id: str, registry_entry: dict, cache_dir: str) -> tuple[str, str]:
    """Reuse a renamed cached projector or download the registered file."""
    mmproj_file = registry_entry.get("mmproj_file", DEFAULT_MMPROJ_FILE)
    mmproj_repo = registry_entry.get("mmproj_repo", repo_id)

    for alias in registry_entry.get("mmproj_cache_aliases", []):
        cached = os.path.join(cache_dir, alias)
        if os.path.isfile(cached) and os.path.getsize(cached) > 0:
            return os.path.normpath(cached), mmproj_repo

    revision = registry_entry.get("hf_revision") if mmproj_repo == repo_id else None
    download_options = {"revision": revision} if revision else {}
    mmproj_path = _download_gguf(mmproj_repo, mmproj_file, cache_dir, **download_options)
    return os.path.normpath(mmproj_path), mmproj_repo


# Minimum llama.cpp build Maestro requires. Builds below this lack correct
# support for newer model architectures we ship. Qwen3.5's hybrid qwen35
# architecture first required b9632; Qwen3.8-27B additionally needs the
# corrected DeltaNet CUDA path in b10450 or newer. Older builds can appear to
# load and run Qwen3.8 normally while returning corrupted tokens, so this is a
# hard compatibility floor rather than an optional performance update.
MIN_LLAMA_BUILD = 10450
# b10450 contains the required CUDA fix but its release has no platform
# binaries. b10453 is the first newer release with the normal Windows/Linux
# asset set, so it is the offline/API-rate-limit fallback.
FALLBACK_LLAMA_TAG = "b10453"

_LLAMA_RUNTIME_RECEIPT = ".maestro_llama_runtime.json"
_WINDOWS_LLAMA_CUDA_FILES = (
    "cudart64_12.dll",
    "cublas64_12.dll",
    "cublasLt64_12.dll",
)


def _positive_llama_build(value: str):
    """Extract a meaningful llama.cpp build number from text.

    Some official release binaries report ``version: 0 (unknown)`` even
    though the archive itself is tagged with a current ``bNNNN`` release.
    Build zero is missing metadata, not evidence that the binary predates
    every real llama.cpp release.
    """

    import re

    text = str(value or "")
    match = re.search(r"^version:.*?\(build\s+b?(\d+)\b", text, re.IGNORECASE | re.MULTILINE)
    if not match:
        match = re.search(r"^version:\s*b?(\d+)(?:\s|$)", text, re.IGNORECASE | re.MULTILINE)
    if not match:
        return None
    build = int(match.group(1))
    return build if build > 0 else None


def _llama_release_build(tag: str):
    """Return the numeric build encoded by a llama.cpp release tag."""

    import re

    match = re.fullmatch(r"b?(\d+)", str(tag or "").strip(), re.IGNORECASE)
    if not match:
        return None
    build = int(match.group(1))
    return build if build > 0 else None


def _llama_release_has_assets(release_info: dict, asset_specs, minimum_build=MIN_LLAMA_BUILD) -> bool:
    """Return whether a release is a new-enough binary ``bNNNN`` build.

    llama.cpp's stable releases are now lightweight version pointers (for
    example ``v0.2.0``) whose only asset is ``nightly-tag.txt``.  Treating
    that version tag as a binary release makes Maestro invent archive names
    that do not exist.  The actual platform archives remain attached to the
    referenced ``bNNNN`` nightly release.
    """

    if not isinstance(release_info, dict):
        return False
    build = _llama_release_build(release_info.get("tag_name", ""))
    if build is None or build < minimum_build:
        return False

    assets = release_info.get("assets", [])
    if not isinstance(assets, list):
        return False
    for prefix, contains in asset_specs:
        if not any(
            str(asset.get("name", "")).startswith(prefix)
            and contains in str(asset.get("name", ""))
            and bool(asset.get("browser_download_url"))
            for asset in assets
            if isinstance(asset, dict)
        ):
            return False
    return True


def _llama_nightly_pointer_url(release_info: dict):
    """Return the official nightly-tag pointer URL from a stable release."""

    if not isinstance(release_info, dict):
        return None
    assets = release_info.get("assets", [])
    if not isinstance(assets, list):
        return None
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        if str(asset.get("name", "")).lower() == "nightly-tag.txt":
            return asset.get("browser_download_url") or None
    return None


def _llama_runtime_receipt_path(bin_dir: str) -> str:
    return os.path.join(bin_dir, _LLAMA_RUNTIME_RECEIPT)


def _read_llama_runtime_receipt(bin_dir: str) -> dict:
    import json

    try:
        with open(_llama_runtime_receipt_path(bin_dir), "r", encoding="utf-8") as handle:
            receipt = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    return receipt if isinstance(receipt, dict) else {}


def _write_llama_runtime_receipt(bin_dir: str, *, tag: str, build, backend=None) -> None:
    """Atomically record which release supplied the installed executable."""

    import json

    path = _llama_runtime_receipt_path(bin_dir)
    temporary = f"{path}.{os.getpid()}.tmp"
    receipt = {
        "schema_version": 1,
        "release_tag": str(tag or ""),
        "build": int(build) if build else None,
        "installed_at": int(time.time()),
    }
    if backend:
        receipt["backend"] = backend
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2)
        os.replace(temporary, path)
    finally:
        if os.path.isfile(temporary):
            try:
                os.remove(temporary)
            except OSError:
                pass


class _LlamaRuntimeLibraryError(RuntimeError):
    """A cached executable cannot load its packaged shared libraries."""


def _llama_server_env(exe_path: str):
    import sys

    if not sys.platform.startswith("linux"):
        return None  # Inherit the environment unchanged on Windows.
    environment = os.environ.copy()
    library_dir = os.path.dirname(os.path.abspath(exe_path))
    existing = environment.get("LD_LIBRARY_PATH", "")
    environment["LD_LIBRARY_PATH"] = library_dir + (os.pathsep + existing if existing else "")
    return environment


def _extract_llama_tar(archive_path: str, bin_dir: str) -> None:
    """Flatten the runtime, including the SONAME aliases required by Linux.

    Materialize archive-local links as files so extraction also works without
    symlink privileges. Never follow links into the host filesystem.
    """
    import posixpath
    import shutil
    import tarfile
    import tempfile

    def archive_name(name):
        normalized = posixpath.normpath(name)
        if (posixpath.isabs(normalized) or normalized == ".."
                or normalized.startswith("../") or "\\" in normalized):
            raise ValueError(f"Unsafe llama.cpp archive path: {name}")
        return normalized

    with tarfile.open(archive_path, "r:gz") as archive:
        members = {archive_name(member.name): member for member in archive.getmembers()}
        for name, member in members.items():
            if not (member.isfile() or member.issym() or member.islnk()):
                continue
            source = member
            source_name = name
            visited = set()
            while source.issym() or source.islnk():
                if source_name in visited:
                    raise ValueError(f"Cyclic llama.cpp archive link: {name}")
                visited.add(source_name)
                target_name = source.linkname
                if source.issym():
                    target_name = posixpath.join(posixpath.dirname(source_name), target_name)
                source_name = archive_name(target_name)
                source = members.get(source_name)
                if source is None:
                    raise ValueError(f"Missing llama.cpp archive link target: {name}")
            if not source.isfile():
                raise ValueError(f"Invalid llama.cpp archive link target: {name}")
            target = os.path.join(bin_dir, posixpath.basename(name))
            # Replace the entry itself, including any old user-created link,
            # instead of opening that link's destination for writing.
            temp_path = None
            try:
                with archive.extractfile(source) as src, tempfile.NamedTemporaryFile(dir=bin_dir, delete=False) as dst:
                    temp_path = dst.name
                    shutil.copyfileobj(src, dst)
                os.chmod(temp_path, source.mode & 0o777)
                os.replace(temp_path, target)
            finally:
                if temp_path and os.path.isfile(temp_path):
                    os.remove(temp_path)


def _llama_server_build(exe_path: str):
    """Return the installed llama-server's llama.cpp build number, or None if
    it can't be determined (e.g. unexpected --version format)."""
    try:
        import subprocess
        kwargs = {"env": _llama_server_env(exe_path)}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        out = subprocess.run(
            [exe_path, "--version"], capture_output=True, text=True, timeout=20, **kwargs
        )
        output = (out.stdout or "") + (out.stderr or "")
        if out.returncode and "error while loading shared libraries" in output:
            raise _LlamaRuntimeLibraryError(output.strip())
        return _positive_llama_build(output)
    except _LlamaRuntimeLibraryError:
        raise
    except Exception:
        pass
    return None


def _ensure_llama_server(bin_dir: str, device: str = "cpu", *, minimum_tag=None) -> None:
    """Auto-download llama-server from llama.cpp GitHub releases if missing.

    Picks the appropriate prebuilt binary for the current platform:
      - Windows + CUDA (default for Maestro on NVIDIA): bin-win-cuda-12.4-x64.zip
      - Linux CPU: bin-ubuntu-x64.tar.gz (CPU-only)
      - Linux CUDA: build/cache the matching upstream release with GGML_CUDA
      - macOS / AMD: not supported by Maestro itself (Pinokio install gates these),
        but if someone gets here, raise with a clear message.

    Uses urllib + zipfile/tarfile from the stdlib so no extra deps needed.
    Resolves GitHub's latest stable release to its referenced binary nightly
    tag when needed. Falls back to a known-good pinned tag if the API is
    unreachable (rate-limited, offline, etc.) so this still works on
    locked-down networks.

    Side effect: writes binaries to bin_dir/. Idempotent — exits early
    if a new-enough exe already exists; re-downloads the latest if the
    installed build is older than the required runtime, including any
    higher model-specific floor.
    """
    import sys
    import json
    import zipfile
    import shutil
    from urllib.parse import quote
    from urllib.request import Request, urlopen
    from urllib.error import URLError, HTTPError

    is_windows = sys.platform.startswith("win")
    is_linux = sys.platform.startswith("linux")
    linux_cuda = is_linux and device == "cuda"
    fallback_tag = minimum_tag or FALLBACK_LLAMA_TAG
    minimum_build = _llama_release_build(minimum_tag) or MIN_LLAMA_BUILD
    exe_name = "llama-server.exe" if is_windows else "llama-server"
    exe_path = os.path.join(bin_dir, exe_name)
    exe_exists = os.path.isfile(exe_path)
    broken_libraries = False
    try:
        reported_build = _llama_server_build(exe_path) if exe_exists else None
    except _LlamaRuntimeLibraryError as error:
        print(f"[LLM] Repairing incomplete llama.cpp runtime: {error}")
        broken_libraries = True
        reported_build = None
    receipt = _read_llama_runtime_receipt(bin_dir)
    receipt_build = _llama_release_build(receipt.get("release_tag", ""))
    if receipt_build is None:
        try:
            stored_build = int(receipt.get("build") or 0)
        except (TypeError, ValueError):
            stored_build = 0
        receipt_build = stored_build if stored_build > 0 else None

    known_build = reported_build or receipt_build
    needs_executable = not exe_exists or broken_libraries
    if exe_exists and (
        (known_build is not None and known_build < minimum_build)
        or (known_build is None and minimum_tag is not None)
    ):
        needs_executable = True
        print(
            f"[LLM] llama-server build {known_build or 'unknown'} requires {minimum_build} or newer; "
            "upgrading to the latest llama.cpp release."
        )

    missing_cuda_files = []
    if is_windows:
        missing_cuda_files = [
            filename
            for filename in _WINDOWS_LLAMA_CUDA_FILES
            if not os.path.isfile(os.path.join(bin_dir, filename))
        ]
    needs_cudart = bool(missing_cuda_files)

    if linux_cuda:
        from services.llama_linux_runtime import probe_cuda, require_cuda
        if not needs_executable:
            devices, _ = probe_cuda(exe_path, _llama_server_env(exe_path))
            if devices:
                return
            # A known CUDA build with no visible GPU needs driver/library repair,
            # not an expensive rebuild on every load attempt.
            import glob
            if receipt.get("backend") == "cuda" or glob.glob(os.path.join(bin_dir, "libggml-cuda.so*")):
                require_cuda(exe_path, _llama_server_env(exe_path))
            print("[LLM] Cached Linux llama-server has no CUDA device; replacing the CPU runtime.")
        needs_executable = True

    # Unknown/zero version metadata is deliberately accepted. Official
    # llama.cpp archives have occasionally shipped that way; repeatedly
    # replacing the same binary cannot make its embedded metadata improve.
    if not needs_executable and not needs_cudart:
        return

    if not (is_windows or is_linux):
        raise RuntimeError(
            f"Auto-download of llama-server is supported on Windows and Linux only. "
            f"Detected platform: {sys.platform}. Download manually from "
            "https://github.com/ggml-org/llama.cpp/releases and place llama-server "
            f"in {bin_dir}."
        )

    os.makedirs(bin_dir, exist_ok=True)

    # Asset selection. cu12.4 build chosen because it's broadly compatible
    # with CUDA 12.x and 13.x drivers (forward compat within major).
    #
    # Windows: download TWO assets:
    #   1. llama-b<tag>-bin-win-cuda-12.4-x64.zip — the actual binaries
    #   2. cudart-llama-bin-win-cuda-12.4-x64.zip — CUDA runtime DLLs
    #      (cudart64_12.dll, cublas64_12.dll, etc). Required because
    #      llama-server needs them at runtime and we can't assume the
    #      user has system-wide CUDA — Pinokio's AI bundle installs it
    #      but a manual install or weird env may not have it on PATH.
    #      Putting them next to llama-server.exe lets it find them
    #      regardless of system state.
    # Linux's Ubuntu archive is CPU-only. For CUDA, resolve the same release
    # tag below but build its source rather than downloading that archive.
    #
    # Both assets are matched by:
    #   (must_start_with, must_contain)
    # The startswith check disambiguates "llama-b..." from "cudart-..."
    # (both contain "bin-win-cuda-12.4-x64.zip" and we must download
    # the right one — and on Windows, both).
    if is_windows:
        asset_specs = []
        if needs_executable:
            asset_specs.append(("llama-", "bin-win-cuda-12.4-x64.zip"))
        if needs_cudart:
            asset_specs.append(("cudart-", "bin-win-cuda-12.4-x64.zip"))
        archive_ext = ".zip"
    else:  # linux
        asset_specs = [("llama-", "bin-ubuntu-x64.tar.gz")]
        archive_ext = ".tar.gz"

    # Query GitHub for the latest release. llama.cpp's current stable release
    # contains only a nightly-tag.txt pointer; the real platform archives are
    # attached to that referenced bNNNN release. Older GitHub layouts exposed
    # the binary bNNNN release directly, so support both forms. If resolution
    # fails, use a pinned known-good build.
    if needs_executable and not exe_exists:
        print("[LLM] llama-server not found; resolving a llama.cpp release...")
    elif needs_cudart and not needs_executable:
        print(
            "[LLM] llama.cpp CUDA runtime is incomplete "
            f"(missing {', '.join(missing_cuda_files)}); repairing it..."
        )
    else:
        print("[LLM] Resolving the latest compatible llama.cpp release...")
    release_info = None
    tag = fallback_tag

    def _github_json(url: str) -> dict:
        req = Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Maestro-llama-runtime",
            },
        )
        with urlopen(req, timeout=15) as response:
            payload = json.load(response)
        return payload if isinstance(payload, dict) else {}

    try:
        latest_release = _github_json(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
        )
        if _llama_release_has_assets(latest_release, asset_specs, minimum_build):
            release_info = latest_release
            tag = str(release_info.get("tag_name", fallback_tag))
        else:
            pointer_url = _llama_nightly_pointer_url(latest_release)
            if not pointer_url:
                raise RuntimeError(
                    "latest release has neither compatible binaries nor a nightly tag pointer"
                )
            pointer_request = Request(
                pointer_url,
                headers={"User-Agent": "Maestro-llama-runtime"},
            )
            with urlopen(pointer_request, timeout=15) as response:
                nightly_tag = response.read(64).decode("utf-8", errors="replace").strip()
            nightly_build = _llama_release_build(nightly_tag)
            if nightly_build is None or nightly_build < minimum_build:
                raise RuntimeError(
                    f"nightly pointer returned incompatible tag {nightly_tag!r}"
                )
            candidate = _github_json(
                "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/"
                f"{quote(nightly_tag, safe='')}"
            )
            if not _llama_release_has_assets(candidate, asset_specs, minimum_build):
                raise RuntimeError(
                    f"nightly release {nightly_tag} lacks the required platform assets"
                )
            release_info = candidate
            tag = nightly_tag
            print(
                f"[LLM] llama.cpp stable release points to binary nightly {tag}; "
                "using its platform archives."
            )
    except (
        URLError,
        HTTPError,
        json.JSONDecodeError,
        TimeoutError,
        UnicodeDecodeError,
        RuntimeError,
    ) as e:
        print(
            f"[LLM] Could not resolve a compatible current llama.cpp binary ({e}); "
            "falling back to pinned tag "
            f"{fallback_tag}"
        )
        tag = fallback_tag
        release_info = None

    if linux_cuda:
        from services.llama_linux_runtime import build_cuda_runtime
        build_cuda_runtime(bin_dir, tag, _llama_server_env)
        _write_llama_runtime_receipt(
            bin_dir, tag=tag, build=_llama_server_build(exe_path) or _llama_release_build(tag), backend="cuda",
        )
        print(f"[LLM] CUDA llama-server installed to {exe_path}")
        return

    # Resolve each asset spec to a download URL — prefer GitHub API
    # (handles tag drift gracefully) but fall back to a constructed URL.
    asset_urls = []
    api_assets = (release_info or {}).get("assets", [])
    for prefix, contains in asset_specs:
        url = None
        for asset in api_assets:
            name = asset.get("name", "")
            if name.startswith(prefix) and contains in name:
                url = asset.get("browser_download_url")
                break
        if not url:
            # Construct conventional URL — works as long as the asset
            # naming convention is stable across releases.
            if prefix == "llama-":
                guess_name = f"{prefix}{tag}-{contains}"
            else:
                # cudart asset name doesn't include the tag (verified
                # via the API listing — cudart-llama-bin-win-cuda-12.4-x64.zip).
                guess_name = f"{prefix}llama-{contains}"
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{guess_name}"
        asset_urls.append(url)

    # Download + extract each asset in turn.
    for asset_url in asset_urls:
        print(f"[LLM] Downloading {os.path.basename(asset_url)} (~one-time setup, may take 1-2 min)...")
        archive_path = os.path.join(bin_dir, f"_llama_download_temp{archive_ext}")
        try:
            # Stream download so the user isn't waiting on full buffering
            with urlopen(asset_url, timeout=600) as r, open(archive_path, "wb") as f:
                total_bytes = int(r.headers.get("Content-Length", 0))
                downloaded = 0
                chunk_size = 1024 * 1024  # 1 MB chunks
                last_pct = -10
                while True:
                    chunk = r.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        pct = (downloaded * 100) // total_bytes
                        if pct - last_pct >= 10:
                            print(f"[LLM]   {pct}% ({downloaded // (1024*1024)} / {total_bytes // (1024*1024)} MB)")
                            last_pct = pct
            print("[LLM] Extracting...")

            # Extract — Windows zips and Linux tarballs have different layouts.
            # llama.cpp's win zips put binaries in a top-level "build/bin/"
            # or similar subdirectory; flatten everything to bin_dir for
            # simplicity (llama-server expects siblings of itself, not
            # a nested layout).
            if archive_ext == ".zip":
                with zipfile.ZipFile(archive_path) as z:
                    for member in z.infolist():
                        if member.is_dir():
                            continue
                        flat_name = os.path.basename(member.filename)
                        if not flat_name:
                            continue
                        target = os.path.join(bin_dir, flat_name)
                        with z.open(member) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            else:  # tar.gz
                _extract_llama_tar(archive_path, bin_dir)
        finally:
            try:
                os.remove(archive_path)
            except OSError:
                pass

    if not os.path.isfile(exe_path):
        raise FileNotFoundError(
            f"Downloaded llama.cpp release but {exe_name} not found in {bin_dir} "
            f"after extraction. Tried: {asset_urls}"
        )
    if needs_executable:
        installed_build = _llama_server_build(exe_path) or _llama_release_build(tag)
        _write_llama_runtime_receipt(
            bin_dir,
            tag=tag,
            build=installed_build,
        )
    print(f"[LLM] llama-server installed to {exe_path}")


def _get_server_exe(device: str = "cpu", *, minimum_tag=None, runtime_subdir=None) -> str:
    """Find the llama-server executable, downloading it on first use if missing.

    Lazy-download pattern matches the model-weights flow: nothing is
    fetched until the user actually triggers their first LLM call. The
    download is one-time (~50-100 MB) and cached in bin_dir, so
    subsequent loads are instant.
    """
    bin_dir = os.path.abspath(os.environ.get("MAESTRO_LLAMA_BIN", DEFAULT_BIN_DIR))
    if runtime_subdir:
        bin_dir = os.path.join(bin_dir, runtime_subdir)
    runtime_options = {"minimum_tag": minimum_tag} if minimum_tag else {}
    _ensure_llama_server(bin_dir, device=device, **runtime_options)
    if os.name == "nt":
        return os.path.join(bin_dir, "llama-server.exe")
    return os.path.join(bin_dir, "llama-server")


_MTP_RUNTIME_CAPABILITY_CACHE: dict[tuple, tuple[bool, str]] = {}
_MTP_RUNTIME_CAPABILITY_LOCK = threading.Lock()


def _check_mtp_runtime_capability(server_exe: str) -> None:
    """Require this llama-server binary to advertise both native MTP flags.

    The short help probe is bounded and cached against the executable path
    and file identity/stat so switching runtime builds rechecks capability.
    """
    resolved = os.path.normcase(os.path.realpath(os.path.abspath(server_exe)))
    try:
        stat = os.stat(server_exe)
        identity = (
            resolved, getattr(stat, "st_dev", None), getattr(stat, "st_ino", None),
            stat.st_size, getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)),
        )
    except OSError:
        identity = (resolved, None, None, None, None)

    with _MTP_RUNTIME_CAPABILITY_LOCK:
        result = _MTP_RUNTIME_CAPABILITY_CACHE.get(identity)
    if result is None:
        cache_result = False
        try:
            kwargs = {"env": _llama_server_env(server_exe)}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            help_result = subprocess.run(
                [server_exe, "--help"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                **kwargs,
            )
            help_text = (help_result.stdout or "") + "\n" + (help_result.stderr or "")
            if help_result.returncode != 0:
                result = (
                    False,
                    f"the --help command exited with code {help_result.returncode}",
                )
            else:
                missing = [
                    flag for flag in ("--spec-type", "--spec-draft-n-max", "draft-mtp")
                    if flag not in help_text
                ]
                if missing:
                    result = (False, f"the --help output is missing {', '.join(missing)}")
                else:
                    result = (True, "")
                # A completed help response is definitive, whether or not it
                # advertises the required MTP mode.
                cache_result = True
        except Exception as exc:
            result = (False, f"the --help capability check failed: {exc}")
        if cache_result:
            with _MTP_RUNTIME_CAPABILITY_LOCK:
                _MTP_RUNTIME_CAPABILITY_CACHE[identity] = result

    supported, reason = result
    if not supported:
        detail = f" Details: {reason}." if reason else ""
        raise RuntimeError(
            "Native MTP acceleration was requested, but this llama-server "
            "does not expose the required --spec-type and --spec-draft-n-max "
            "options. Update Maestro's llama.cpp runtime or disable MTP "
            f"acceleration, then retry.{detail}"
        )


def load_model(
    model_id: str = "",
    device: str = "cpu",
    force_reload: bool = False,
    provider: str = "local",
    remote_url: str = "",
    api_key: str = "",
    *,
    mtp_acceleration: bool = False,
) -> None:
    """Load an LLM model. Supports local (llama-server), remote (OpenAI-compatible),
    OpenAI API, and Anthropic API providers.

    Args:
        model_id: Model ID (HF repo for local, model name for remote/API)
        device: "cpu" or "cuda" (local only)
        force_reload: If True, restart even if already running
        provider: "local" | "remote" | "openai" | "anthropic"
        remote_url: Base URL for remote/openai servers (e.g. http://192.168.1.100:1234)
        api_key: API key for openai/anthropic providers
        mtp_acceleration: Enable native MTP only for a local registry model
            whose exact weights are marked as MTP-capable.
    """
    global _model_id, _device, _server_port, _vision_available, _mtp_acceleration, _runtime_details
    global _provider, _remote_url, _api_key

    # Handle remote/API providers — no subprocess needed
    if provider in ("remote", "openai", "anthropic"):
        if provider in ("remote", "openai"):
            remote_url = _openai_compatible_server_url(provider, remote_url)
        if not str(model_id or "").strip():
            raise ValueError("Choose a model for the selected LLM provider in Settings.")
        with _lock:
            if (
                is_loaded()
                and _model_id == model_id
                and _provider == provider
                and _remote_url == remote_url
                and _api_key == api_key
                and not _mtp_acceleration
                and not force_reload
            ):
                return
            if _process is not None:
                _unload_inner()
            _mtp_acceleration = False
            _provider = provider
            _remote_url = remote_url
            _api_key = api_key
            _model_id = model_id
            _device = provider
            # Remote capability is not discoverable from the provider-neutral
            # model ID. Send image inputs and let the provider report when a
            # selected model does not accept them.
            _vision_available = True
            print(f"[LLM] Connected to {provider} provider: model={model_id}, url={remote_url or 'API'}")
            _reset_idle_timer()
        return

    repo_id = model_id or DEFAULT_HF_REPO
    registry_entry = MODEL_REGISTRY.get(repo_id, {})
    device = local_model_device(repo_id, device)
    if device == "cuda":
        # Direct writer loads and Director song writing can bypass WGP's
        # normal model switch. Do this before acquiring the writer lock.
        from services.ace_music_flash_runtime import release_ace_music_flash
        release_ace_music_flash(wait=False)
    mtp_requested = (
        provider == "local"
        and mtp_acceleration is True
        and registry_entry.get("supports_mtp") is True
    )
    _provider = "local"
    _remote_url = ""
    _api_key = ""

    with _lock:
        if (
            is_loaded()
            and _model_id == repo_id
            and _device == device
            and _runtime_details.get("mtp_requested", _mtp_acceleration) == mtp_requested
            and not force_reload
        ):
            return

        _unload_inner()
        print(f"[LLM] Loading model: {repo_id} on {device}")

        if repo_id in qwen4_wangp.MODEL_IDS:
            port = _find_free_port()
            launch = qwen4_wangp.prepare(repo_id, get_model_dir(), port, prefer_mtp=mtp_requested)
            _server_port = port
            _launch_local_server(
                launch.command, launch.env, label="WanGP Qwen4 worker",
                cwd=launch.cwd, load_timeout=540,
            )
            profile = launch.profile
            _model_id = repo_id
            _device = device
            _mtp_acceleration = profile.draft == "mtp"
            _runtime_details = {
                "runtime": "wangp",
                "mtp_requested": mtp_requested,
                "quantization": profile.quantization,
                "context_tokens": qwen4_wangp.CONTEXT_TOKENS,
                "speculative_decoding": profile.draft,
                "fast_cpu_experts": profile.fast_cpu_experts,
                "lm_kernels": profile.lm_parts,
            }
            print(f"[LLM] WanGP Qwen4 model loaded: {repo_id} on {device}, port {port}")
            return

        # Detect CPU-only/missing CUDA runtimes before downloading large weights.
        minimum_tag = registry_entry.get("llama_min_tag")
        runtime_options = {"minimum_tag": minimum_tag} if minimum_tag else {}
        if runtime_subdir := registry_entry.get("llama_runtime_subdir"):
            runtime_options["runtime_subdir"] = runtime_subdir
        server_exe = _get_server_exe(device=device, **runtime_options)
        if mtp_requested:
            _check_mtp_runtime_capability(server_exe)
        cuda_devices = []
        if device == "cuda":
            from services.llama_linux_runtime import require_cuda
            cuda_devices = require_cuda(server_exe, _llama_server_env(server_exe))
            print(f"[LLM] Verified CUDA devices: {', '.join(cuda_devices)}")

        base_cache_dir = get_model_dir()

        # Look up GGUF filename from registry, fall back to convention
        repo_basename = repo_id.split("/")[-1] if "/" in repo_id else repo_id
        model_stem = repo_basename.replace("-GGUF", "")
        if repo_id in MODEL_REGISTRY:
            gguf_file = MODEL_REGISTRY[repo_id]["gguf_file"]
        else:
            gguf_file = f"{model_stem}-Q4_K_S.gguf"

        # Use model-specific subdirectory to avoid cache collisions between models
        dir_override = MODEL_REGISTRY.get(repo_id, {}).get("cache_dir_override")
        cache_dir = os.path.join(base_cache_dir, dir_override or model_stem)
        os.makedirs(cache_dir, exist_ok=True)

        revision = registry_entry.get("hf_revision")
        download_options = {"revision": revision} if revision else {}
        gguf_path = _download_gguf(repo_id, gguf_file, cache_dir, **download_options)
        gguf_path = os.path.normpath(gguf_path)

        # Try to download mmproj for vision support (optional — not all models have it)
        mmproj_path = None
        if registry_entry.get("mmproj_file", DEFAULT_MMPROJ_FILE) is not None:
            try:
                mmproj_path, mmproj_repo = _resolve_mmproj(
                    repo_id, registry_entry, cache_dir
                )
                print(f"[LLM] Vision support: mmproj loaded from {mmproj_repo}")
            except Exception as e:
                print(f"[LLM] No mmproj available (vision disabled): {e}")

        _vision_available = mmproj_path is not None or registry_entry.get("native_vision", False)

        _server_port = _find_free_port()

        extra_flags = registry_entry.get("extra_flags", [])

        # Most models ship a sane jinja chat template inside the GGUF and
        # benefit from --jinja so llama-server honors thinking-mode kwargs
        # like enable_thinking. A small number of fine-tunes ship a
        # "neutral"/generic embedded template that breaks the model's
        # expected role markers — those entries can opt out by setting
        # `disable_jinja: True` in the registry, typically alongside a
        # `--chat-template <name>` override in extra_flags to force the
        # canonical built-in template (e.g. "gemma" for Gemma 4 fine-tunes
        # with broken embedded templates).
        cmd = [
            server_exe,
            "--model", gguf_path,
            "--host", "127.0.0.1",
            "--port", str(_server_port),
            "--threads", str(max(os.cpu_count() // 2, 2)),
        ]
        if not registry_entry.get("disable_jinja", False):
            cmd.append("--jinja")

        # Use model-specific context size if provided, otherwise default
        if "-c" in extra_flags:
            cmd += extra_flags
        else:
            cmd += ["--ctx-size", "65536"] + extra_flags

        if mmproj_path:
            cmd += ["--mmproj", mmproj_path]
            # Force ONE image per encode batch. llama-server's
            # clip_image_batch_encode sizes its output buffer for a single
            # image, but the mtmd batcher groups same-processed-shape images
            # from one request into one batch — two identically-sized images
            # (e.g. Director's start-frame references, both 432x768) then
            # abort the server ("Output buffer size mismatch", build 9632)
            # and the client sees a bare connection reset. A cap of 1 token
            # per batch means every image always exceeds it and is encoded
            # alone (the batcher always admits at least one image).
            # Verified against the exact crashing request.
            if "--mtmd-batch-max-tokens" not in extra_flags:
                cmd += ["--mtmd-batch-max-tokens", "1"]

        if device == "cuda":
            cmd += ["--device", ",".join(cuda_devices)]
            # Use -ngl from extra_flags if present, otherwise default to all layers
            if "-ngl" in extra_flags:
                pass  # already included via extra_flags
            else:
                cmd += ["--n-gpu-layers", "-1"]
        else:
            cmd += ["--n-gpu-layers", "0", "--device", "none", "--no-mmproj-offload"]

        if mtp_requested:
            cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]

        file_size_gb = os.path.getsize(gguf_path) / 1e9
        _launch_local_server(
            cmd, _llama_server_env(server_exe), label="llama-server",
            load_timeout=max(60, int(file_size_gb * 15)),
        )
        _model_id = repo_id
        _device = device
        _mtp_acceleration = mtp_requested
        print(f"[LLM] Model loaded: {repo_id} ({file_size_gb:.2f} GB) on {device}, port {_server_port}")


def _launch_local_server(cmd, env, *, label, load_timeout, cwd=None):
    """Supervise either local server and keep the startup diagnostics."""
    global _process
    print(f"[LLM] Starting {label} on port {_server_port}")
    try:
        _process = subprocess.Popen(
            cmd,
            env=env,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        _start_log_reader(_process)
        for _ in range(load_timeout):
            if _process.poll() is not None:
                if _log_reader:
                    _log_reader.join(timeout=1)
                output = _server_log_tail(30)
                raise RuntimeError(f"{label} exited with code {_process.returncode}:\n{output[-2000:]}")
            try:
                response = requests.get(f"{_server_url()}/health", timeout=1)
                if response.status_code == 200:
                    data = response.json() if response.text else {}
                    if data.get("status", "ok") in {"ok", "ready"}:
                        return
                elif label == "WanGP Qwen4 worker" and response.status_code == 503:
                    data = response.json()
                    if data.get("status") == "error":
                        raise RuntimeError(f"{label} could not load: {data.get('error') or _server_log_tail(15)}")
            except (requests.ConnectionError, requests.Timeout):
                pass
            time.sleep(1)
        raise RuntimeError(
            f"{label} did not become ready within {load_timeout}s.\n"
            f"Server output:\n{_server_log_tail(30)}"
        )
    except BaseException:
        _unload_inner()
        raise


def _cancel_idle_timer():
    """Cancel any pending idle-unload timer."""
    global _idle_timer, _idle_generation
    with _lock:
        _idle_generation += 1
        if _idle_timer is not None:
            _idle_timer.cancel()
            _idle_timer = None


def _reset_idle_timer():
    """Start the idle timeout only after all requests/workflows have finished."""
    global _idle_timer
    with _lock:
        _cancel_idle_timer()
        if _active_uses or not is_loaded():
            return
        _idle_timer = threading.Timer(
            _idle_timeout, _auto_unload, args=(_idle_generation,),
        )
        _idle_timer.daemon = True
        _idle_timer.start()


def _auto_unload(generation: int):
    """Called by the idle timer to unload the LLM after inactivity."""
    global _idle_timer
    with _lock:
        # cancel() cannot stop a callback already dispatched by its thread.
        # An old callback must not clear a newer timer or unload a new use.
        if generation != _idle_generation or _active_uses:
            return
        _idle_timer = None
        if is_loaded():
            print("[LLM] Auto-unloading after idle timeout")
            unload_model()


@contextmanager
def keep_loaded():
    """Protect active calls and multi-pass planning from idle-only unloading.

    Nested/concurrent users share one count. Explicit unloads still work,
    and the idle timeout resumes after the final user exits, even on error.
    This does not load a model or hold a mutex during model inference.
    """
    global _active_uses
    with _lock:
        _cancel_idle_timer()
        _active_uses += 1
    try:
        yield
    finally:
        with _lock:
            _active_uses -= 1
            if not _active_uses:
                _reset_idle_timer()


def _start_log_reader(proc: subprocess.Popen) -> None:
    """Drain llama-server's stdout into `_server_log` in the background.

    Prevents the OS pipe from filling (which deadlocks the server) and
    keeps a rolling tail for crash diagnosis. The thread ends on its own
    when the pipe closes (i.e. the process exits).

    Also mirrors every line to logs/llm/llama-server.log (fresh file per
    server launch) — the in-memory tail dies with the process, and a
    server crash mid-request is exactly the moment a postmortem needs
    the full output."""
    global _log_reader
    _server_log.clear()
    log_path = None
    try:
        log_dir = os.path.join(_BASE_DIR, "..", "..", "logs", "llm")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "llama-server.log")
    except Exception:
        pass

    def _drain():
        log_file = None
        gemma_compat_noted = False
        if log_path:
            try:
                log_file = open(log_path, "w", encoding="utf-8", errors="replace")
            except Exception:
                log_file = None
        try:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode(errors="replace").rstrip("\n")
                if _is_benign_gemma_template_warning(line):
                    # llama.cpp applies its compatibility workaround and keeps
                    # serving. Recording the raw line as a WARNING made users
                    # and crash-tail diagnostics mistake it for the failure.
                    if gemma_compat_noted:
                        continue
                    line = (
                        "[LLM] Gemma 4 embedded chat template is older; "
                        "llama.cpp compatibility mode is active (non-fatal)."
                    )
                    gemma_compat_noted = True
                _server_log.append(line)
                if log_file:
                    try:
                        log_file.write(line + "\n")
                        log_file.flush()
                    except Exception:
                        log_file = None
        except Exception:
            pass
        finally:
            if log_file:
                try:
                    log_file.close()
                except Exception:
                    pass

    _log_reader = threading.Thread(target=_drain, name="llama-log-reader", daemon=True)
    _log_reader.start()


def _server_log_tail(n: int = 20) -> str:
    # Be defensive with logs captured before the reader learned to normalize
    # this warning. It is not evidence of the subsequent request failure.
    lines = [
        line for line in list(_server_log)
        if not _is_benign_gemma_template_warning(line)
    ][-n:]
    return "\n".join(lines) if lines else "(no server output captured)"


def _diagnose_llm_request_failure(exc: Exception) -> "RuntimeError":
    """Turn a raw request failure into an actionable error.

    Distinguishes "the llama-server subprocess died" (the common cause of a
    frozen Director run — bad GGUF quant, VRAM OOM at load, wrong binary)
    from a transient network blip, and quotes the server's last output so
    the pipeline error the user sees names the real cause.
    """
    proc = _process
    if _provider == "local" and proc is not None:
        # A reset socket usually means the subprocess is mid-death; poll()
        # can race the actual exit by a moment. Give it a beat to finish
        # dying so a crash is reported as a crash (with the server's last
        # words) instead of a generic connection error.
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
    if _provider == "local" and proc is not None and proc.poll() is not None:
        code = proc.returncode
        tail = _server_log_tail(40)
        _unload_inner()  # reset singleton so the next call relaunches cleanly
        # Only use OOM wording when the server log actually shows an OOM —
        # services/oom_detect.py substring-matches "out of memory" on error
        # text, so speculative OOM wording here made every server crash pop
        # the "lower VRAM headroom?" recovery banner even when the GPU was
        # nearly empty (e.g. the clip.cpp image-batch abort).
        tail_l = tail.lower()
        if any(s in tail_l for s in ("out of memory", "cudamalloc", "erralloc", "alloc failed")):
            cause = "The GPU ran out of memory mid-request (e.g. a video/image model was still resident)."
        else:
            cause = "This is an internal llama-server failure; see its last output below."
        return RuntimeError(
            f"The local LLM server (llama-server) crashed while generating "
            f"(exit code {code}). {cause} "
            f"Full log: logs/llm/llama-server.log. "
            f"Last server output:\n{tail}"
        )
    if _provider == "local" and proc is None:
        return RuntimeError(
            "The local LLM server is not running. It may have been unloaded "
            "or failed to start — retry, or check the Services settings."
        )
    if _provider == "local":
        # Server still alive — include its recent output anyway; CUDA errors
        # can surface as dropped requests without killing the process.
        tail = _server_log_tail(15)
        return RuntimeError(
            f"LLM request failed: {exc}\nRecent llama-server output:\n{tail}"
        )
    # Remote provider — include the endpoint's explanation. requests'
    # HTTPError string normally contains only the status line, while strict
    # gateways put the actionable "unknown field" / "model not found" detail
    # in their response body.
    detail = ""
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            body = (response.text or "").strip()
        except Exception:
            body = ""
        if body:
            if len(body) > 800:
                body = body[:800] + "... (truncated)"
            detail = f"\nEndpoint response: {body}"
    return RuntimeError(f"LLM request failed: {exc}{detail}")


def _diagnose_llm_image_request_failure(
    exc: Exception,
    *,
    images_attached: bool,
) -> "RuntimeError":
    """Keep provider errors visible and explain likely text-only model failures."""

    error = _diagnose_llm_request_failure(exc)
    if not images_attached:
        return error

    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    try:
        body = (response.text or "").lower() if response is not None else ""
    except Exception:
        body = ""
    image_error = any(
        marker in body
        for marker in ("image", "vision", "multimodal", "image_url", "media_type")
    )
    if status not in (400, 415, 422) and not image_error:
        return error
    return RuntimeError(
        f"{error}\nThis request included image attachments. If the selected "
        "model is text-only or does not accept image inputs, choose a "
        "vision-capable model or retry without images."
    )


def _unload_inner():
    global _process, _model_id, _device, _server_port, _vision_available, _mtp_acceleration, _runtime_details
    _cancel_idle_timer()
    if _process is not None:
        try:
            _process.terminate()
            _process.wait(timeout=10)
        except Exception:
            try:
                _process.kill()
            except Exception:
                pass
    _process = None
    _model_id = ""
    _device = ""
    _server_port = 0
    _vision_available = False
    _mtp_acceleration = False
    _runtime_details = {}
    gc.collect()


def unload_model() -> None:
    with _lock:
        _unload_inner()
        print("[LLM] Model unloaded")


def unload_remote_instance(remote_url: str, api_key: str = "", *,
                           instance_id: str | None = None, model_id: str = "") -> dict:
    """Explicit LM Studio unload, separate from local/idle connection cleanup."""
    from services import lmstudio_management
    with _lock:
        if _active_uses or not _stream_done:
            raise lmstudio_management.ModelBusyError("The writer is busy. Wait for planning to finish before unloading.")
        result = lmstudio_management.unload_model(
            remote_url, api_key, instance_id=instance_id, model_id=model_id,
        )
        if (_provider == "remote" and _remote_url
                and lmstudio_management.server_url(_remote_url) == result["server_url"]
                and _model_id in {result.get("instance_id"), result.get("model_key")}):
            _unload_inner()
        return result


def _image_to_data_url(image_path: str, max_size: int = 768) -> Optional[str]:
    """Read an image file, resize if needed, and return a data URL (base64-encoded).

    Large images are resized so the longest edge is at most *max_size* pixels
    and re-encoded as JPEG to keep the data URL compact for LLM context.
    """
    import base64
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        from PIL import Image
        import io
        img = Image.open(image_path)
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_size:
            scale = max_size / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            # ASCII arrow on purpose: a cp1252 console (plain cmd, some CI
            # shells) can't encode U+2192 and the print would crash the
            # whole vision request mid-flight.
            print(f"[LLM] Resized image for LLM: {w}x{h} -> {img.size[0]}x{img.size[1]}")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{data}"
    except ImportError:
        # PIL not available — send raw file (no resize)
        import mimetypes
        mime, _ = mimetypes.guess_type(image_path)
        if not mime:
            mime = "image/png"
        with open(image_path, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        return f"data:{mime};base64,{data}"


def _user_message(prompt: str, image_paths: Optional[list]) -> dict:
    """Build a user message, failing visibly if a remote image cannot be read."""

    if not image_paths or not _vision_available:
        return {"role": "user", "content": prompt}

    content_parts = []
    for image_path in image_paths:
        try:
            data_url = _image_to_data_url(image_path)
        except Exception as exc:
            if _provider in ("remote", "openai", "anthropic"):
                raise RuntimeError(
                    "Could not attach an image to the remote LLM request. "
                    "Check that each selected image is valid and can be read."
                ) from exc
            raise
        if not data_url:
            if _provider in ("remote", "openai", "anthropic"):
                raise RuntimeError(
                    "Could not attach an image to the remote LLM request. "
                    "Check that each selected image exists and can be read."
                )
            continue
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": data_url},
        })
    content_parts.append({"type": "text", "text": prompt})
    return {"role": "user", "content": content_parts}


def _anthropic_messages(messages: list) -> tuple[str, list]:
    """Convert Maestro's OpenAI-style image blocks to Anthropic Messages blocks."""

    system_text = []
    api_messages = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "system":
            if isinstance(content, str):
                system_text.append(content)
            else:
                converted = _anthropic_content(content)
                if any(block.get("type") != "text" for block in converted):
                    raise ValueError("Anthropic system prompts may contain text only.")
                text = "".join(
                    block.get("text", "")
                    for block in converted
                    if block.get("type") == "text"
                )
                system_text.append(text)
            continue
        api_messages.append({
            "role": role,
            "content": _anthropic_content(content),
        })
    return "\n\n".join(part for part in system_text if part), api_messages


def _anthropic_content(content):
    """Translate content parts; Maestro's images arrive as data URLs."""

    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("Anthropic message content must be text or a list of content blocks.")

    converted = []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError("Unsupported content block in Anthropic message.")
        kind = part.get("type")
        if kind == "text":
            converted.append({"type": "text", "text": part.get("text", "")})
            continue
        if kind != "image_url":
            raise ValueError(f"Anthropic does not support Maestro content block type {kind!r}.")

        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else None
        match = _re.fullmatch(
            r"data:(image/[A-Za-z0-9.+-]+);base64,(.+)",
            str(url or ""),
            flags=_re.DOTALL,
        )
        if match is None:
            raise ValueError(
                "Anthropic image inputs must use a base64 data URL generated from a local image."
            )
        media_type, data = match.groups()
        media_type = media_type.lower()
        if media_type not in {"image/jpeg", "image/png", "image/gif", "image/webp"}:
            raise ValueError(f"Anthropic does not support image media type {media_type!r}.")
        converted.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data,
            },
        })
    return converted


def _messages_have_images(messages: list) -> bool:
    return any(
        isinstance(part, dict) and part.get("type") in {"image_url", "image"}
        for message in messages
        for part in (message.get("content") if isinstance(message.get("content"), list) else [])
    )


@keep_loaded()
@traced
def generate(
    prompt: str,
    system_prompt: str = "",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: Optional[int] = None,
    image_paths: Optional[list] = None,
    thinking_budget: int = 0,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    stop: Optional[list[str]] = None,
    json_schema: Optional[dict] = None,
    remote_json_schema: bool = False,
) -> str:
    """Generate text via llama-server's OpenAI-compatible chat endpoint.

    Args:
        image_paths: Optional list of file paths to images. If provided and
            the model supports vision, images are sent as multimodal content.
        thinking_budget: Extra tokens reserved for model reasoning/thinking.
            Added on top of max_new_tokens so thinking doesn't eat into
            the content budget.
        enable_thinking: If False, disables Qwen3.5's thinking mode via the
            --jinja chat template. If None, uses model default (thinking on).
        reasoning_effort: Optional reasoning tier. Registered writers can
            specify an effort for creative calls that omit this parameter.
        json_schema: Optional JSON Schema dict. Local llama-server uses its
            grammar extension. Remote/OpenAI providers receive strict JSON
            Schema only when ``remote_json_schema`` is explicitly enabled.
        remote_json_schema: Opt in to the OpenAI-compatible strict format for
            a known remote planning call; other remote callers retain the
            historical unconstrained behavior.
    """
    global _stream_buffer, _stream_done, _last_system_prompt, _last_user_prompt
    global _last_thinking_text, _last_generation_metrics

    from services.studio_enhancement import check_cancelled, is_cancellable
    check_cancelled()
    if is_cancellable():
        return generate_streaming(
            prompt, system_prompt=system_prompt, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, seed=seed if seed is not None else -1,
            image_paths=image_paths, thinking_budget=thinking_budget,
            enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
            frequency_penalty=frequency_penalty, presence_penalty=presence_penalty,
            json_schema=json_schema, remote_json_schema=remote_json_schema, stop=stop,
        )

    if not is_loaded():
        raise RuntimeError("LLM not loaded. Call load_model() first.")

    # Cancel idle timer during active request — prevents auto-unload mid-generation.
    # Timer is reset at the END of the request (after response is received).
    _cancel_idle_timer()

    # Grammar-constrained JSON mode requires thinking OFF. The grammar
    # constrains sampling from the FIRST token, so any thinking the chat
    # template force-opens (Gemma's `<|think|>`, Qwen's `<think>`) would
    # trap the model: it could only emit schema-JSON, never the think-close
    # marker, and the parser would file the entire output under
    # reasoning_content with empty content. Forcing enable_thinking=False
    # here makes _prepare_thinking skip every activation path.
    if json_schema is not None:
        enable_thinking = False
        thinking_budget = 0

    # Per-model thinking mode (Gemma vs Qwen)
    system_prompt, enable_thinking, thinking_budget = _prepare_thinking(system_prompt, enable_thinking, thinking_budget)

    _last_system_prompt = system_prompt
    _last_user_prompt = prompt
    _last_thinking_text = ""
    _last_generation_metrics = {}

    total_tokens = max_new_tokens + thinking_budget

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    # Remote provider support is unknown until a request is made; remote
    # load_model() enables this path so image inputs are never discarded.
    messages.append(_user_message(prompt, image_paths))

    payload = {
        "messages": messages,
        "max_tokens": total_tokens,
        "cache_prompt": False,  # Disable prompt caching — system prompt changes between calls (LoRA hints, etc.)
    }
    # Apply caller penalties first, then model/mode defaults. Registry values
    # intentionally win (for example Qwen3.8 uses different official sampling
    # profiles in thinking and non-thinking mode).
    if frequency_penalty > 0:
        payload["frequency_penalty"] = frequency_penalty
    if presence_penalty > 0:
        payload["presence_penalty"] = presence_penalty
    temperature, top_p = _apply_model_defaults(
        temperature,
        top_p,
        payload,
        enable_thinking=enable_thinking,
    )
    payload["temperature"] = max(temperature, 0.01)
    payload["top_p"] = top_p

    if seed is not None and seed >= 0:
        payload["seed"] = seed
    resolved_effort = _apply_reasoning_controls(
        payload,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget,
        reasoning_effort=reasoning_effort,
    )
    # Hard stop sequences. The Director Pass 3 polish path uses this with
    # `<think>` to abort generation the moment a Qwen3.5/3.6 model tries
    # to enter thinking mode despite enable_thinking=False being requested.
    # That cap caps wasted tokens at ~1 (the `<think>` token itself) instead
    # of the previous ~1024 the model would burn before producing nothing.
    #
    # For registry entries with `disable_thinking: True`, automatically
    # inject thinking-marker stop tokens so every call gets the same
    # protection — covers Gemma 4 fine-tunes that auto-activate thinking
    # mode despite chat_template_kwargs saying otherwise. Both Qwen-style
    # (`<think>`) and Gemma-style (`<channel>`, `<|think|>`) markers are
    # included since the supergemma fine-tune emits the latter format.
    combined_stop = list(stop) if stop else []
    if _active_registry_entry().get("disable_thinking", False):
        for tok in ("<think>", "<thinking>", "<|think|>", "<channel>", "<|channel|>"):
            if tok not in combined_stop:
                combined_stop.append(tok)
    if combined_stop:
        payload["stop"] = combined_stop

    # Use llama.cpp's native grammar form locally. Remote OpenAI-compatible
    # endpoints receive strict JSON Schema only for explicit opt-in callers.
    if json_schema is not None:
        if _provider == "local" or _remote_is_loopback_llamacpp():   # native grammar for local llama-swap
            payload["response_format"] = {"type": "json_object", "schema": json_schema}
        elif _provider in ("remote", "openai") and remote_json_schema:
            response_format = _openai_structured_response_format(json_schema)
            if response_format is not None:
                payload["response_format"] = response_format
                print(f"[LLM] Sending strict JSON Schema to provider={_provider}")
            else:
                print(
                    f"[LLM] json_schema requested but provider={_provider} "
                    "requires a compatible object-root schema; sending unconstrained"
                )
        else:
            print(f"[LLM] json_schema requested but provider={_provider} is not opted into remote structured output")

    if _provider == "anthropic":
        return _generate_anthropic(messages, total_tokens, max(temperature, 0.01), top_p)

    try:
        resp = requests.post(
            f"{_server_url()}/v1/chat/completions",
            json=_finalize_payload(payload),
            headers=_api_headers(),
            # (connect, read): fail fast if the server socket is gone;
            # allow a long read for actual generation.
            timeout=(10, 600),
        )
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        # A dead subprocess surfaces here as a ConnectionError; translate it
        # into an actionable error naming the real cause (see the helper).
        raise _diagnose_llm_image_request_failure(
            e,
            images_attached=_messages_have_images(messages),
        ) from e
    resp.encoding = "utf-8"
    data = resp.json()

    choice = data["choices"][0]
    message = choice["message"]
    raw_content = message.get("content") or ""
    reasoning_content = message.get("reasoning_content") or ""
    finish_reason = choice.get("finish_reason", "unknown")
    record_response(raw_content, reasoning_content, complete=finish_reason == "stop")
    usage = data.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", "?")
    completion_tokens = usage.get("completion_tokens", "?")
    print(f"[LLM] Response: {completion_tokens} tokens generated (prompt={prompt_tokens}, finish={finish_reason})")
    if not raw_content:
        print(f"[LLM] WARNING: Server returned empty content despite generating {completion_tokens} tokens (model likely consumed all tokens on internal reasoning)")
        # Check if reasoning_content is available (llama-server may separate it)
        if reasoning_content:
            print(f"[LLM] Reasoning content detected ({len(reasoning_content)} chars) — model used thinking mode.")

    inline_thinking_match = _THINKING_INNER_RE.search(raw_content)
    inline_thinking = inline_thinking_match.group(1) if inline_thinking_match else ""
    inline_gemma_match = _GEMMA_THINKING_INNER_RE.search(raw_content)
    inline_gemma_thinking = inline_gemma_match.group(1) if inline_gemma_match else ""
    _last_thinking_text = reasoning_content or inline_thinking or inline_gemma_thinking

    full_raw = raw_content
    if reasoning_content:
        full_raw = f"<think>{reasoning_content}</think>\n{raw_content}"

    content = _strip_thinking_tags(full_raw)

    if not content.strip() and raw_content:
        print(f"[LLM] WARNING: Model spent all {completion_tokens} tokens on <think> reasoning with nothing left for the answer. Raw starts with: {raw_content[:200]!r}")

    _last_generation_metrics = _build_generation_metrics(
        usage=usage,
        timings=data.get("timings"),
        finish_reason=finish_reason,
        reasoning_text=_last_thinking_text,
        answer_text=content,
        resolved_effort=resolved_effort,
        thinking_budget=thinking_budget,
        max_new_tokens=max_new_tokens,
        total_tokens=total_tokens,
    )
    _log_generation_metrics(_last_generation_metrics)
    with _stream_lock:
        _stream_buffer = full_raw
        _stream_done = True

    _reset_idle_timer()
    return content.strip()


def get_stream_status() -> dict:
    """Return current streaming state for polling."""
    with _stream_lock:
        return {"text": _stream_buffer, "done": _stream_done}


@keep_loaded()
@traced
def generate_streaming(
    prompt: str,
    system_prompt: str = "",
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = -1,
    image_paths: list = None,
    thinking_budget: int = 0,
    enable_thinking: bool = None,
    reasoning_effort: Optional[str] = None,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    json_schema: Optional[dict] = None,
    stop: Optional[list[str]] = None,
    remote_json_schema: bool = False,
) -> str:
    """Generate text using SSE streaming, populating the stream buffer in real-time.

    Same interface as generate(), but tokens appear in _stream_buffer as they arrive.
    Returns the final stripped content (same as generate()).

    Args:
        thinking_budget: Extra tokens reserved for model reasoning/thinking.
            Added on top of max_new_tokens so thinking doesn't eat into
            the content budget. Set to 0 to use max_new_tokens as-is.
        json_schema: Optional JSON Schema dict — uses local llama-server
            grammar or remote strict JSON Schema for opted-in calls. Forces
            thinking OFF (see generate() for the rationale).
        remote_json_schema: Opt in to the OpenAI-compatible strict format for
            a known remote planning call.
    """
    global _stream_buffer, _stream_done, _last_system_prompt, _last_user_prompt, _last_thinking_text
    global _last_generation_metrics
    import re as _re

    from services.studio_enhancement import check_cancelled
    check_cancelled()
    if not is_loaded():
        raise RuntimeError("LLM not loaded. Call load_model() first.")

    # Grammar-constrained JSON mode requires thinking OFF — same rationale
    # as the matching block in generate(): the grammar masks sampling from
    # the first token, so a force-opened think block could never close.
    if json_schema is not None:
        enable_thinking = False
        thinking_budget = 0

    # Per-model thinking mode (Gemma vs Qwen)
    system_prompt, enable_thinking, thinking_budget = _prepare_thinking(system_prompt, enable_thinking, thinking_budget)

    # Store for pipeline dashboard capture (system + user prompt both,
    # so the dashboard can render the full LLM input).
    _last_system_prompt = system_prompt
    _last_user_prompt = prompt
    _last_thinking_text = ""
    _last_generation_metrics = {}

    # Cancel idle timer during active request — prevents auto-unload mid-streaming.
    # Timer is reset at the END of the request (after streaming completes).
    _cancel_idle_timer()

    total_tokens = max_new_tokens + thinking_budget

    with _stream_lock:
        _stream_buffer = ""
        _stream_done = False

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    # Match generate() so remote image paths reach both request modes.
    try:
        messages.append(_user_message(prompt, image_paths))
    except Exception as exc:
        with _stream_lock:
            _stream_buffer = f"Error: {exc}"
            _stream_done = True
        raise

    payload = {
        "messages": messages,
        "max_tokens": total_tokens,
        "stream": True,
        "cache_prompt": False,  # Disable prompt caching — system prompt changes between calls
    }
    if _provider in ("local", "openai"):
        payload["stream_options"] = {"include_usage": True}
    # Apply caller's penalty values FIRST so they're in the payload
    # before _apply_model_defaults runs. The registry-defaults pass below
    # then overrides them when the active model has tuned values
    # (Gemma 4 → no penalty; Qwen 3.x → penalty stays as caller suggested).
    payload["temperature"] = max(temperature, 0.01)
    payload["top_p"] = top_p
    if frequency_penalty > 0:
        payload["frequency_penalty"] = frequency_penalty
    if presence_penalty > 0:
        payload["presence_penalty"] = presence_penalty
    # Per-model sampling defaults — registry wins over caller for any
    # field it specifies. Models without sampling_defaults (e.g. Qwen
    # 3.x) pass through unchanged. See _apply_model_defaults().
    temperature, top_p = _apply_model_defaults(
        temperature,
        top_p,
        payload,
        enable_thinking=enable_thinking,
    )
    payload["temperature"] = max(temperature, 0.01)
    payload["top_p"] = top_p
    if seed is not None and seed >= 0:
        payload["seed"] = seed
    resolved_effort = _apply_reasoning_controls(
        payload,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget,
        reasoning_effort=reasoning_effort,
    )

    # Auto-inject thinking-marker stop tokens for `disable_thinking: True`
    # models. Mirrors the same protection in generate() — see comment there.
    # Critical for Gemma 4 fine-tunes whose embedded chat templates ignore
    # the enable_thinking=false kwarg and auto-enter reasoning mode anyway,
    # burning the entire token budget on `reasoning_content` and returning
    # empty `content`. Stopping on the marker token caps wasted tokens at 1.
    if _active_registry_entry().get("disable_thinking", False):
        stop_tokens = ["<think>", "<thinking>", "<|think|>", "<channel>", "<|channel|>"]
        existing = payload.get("stop") or []
        payload["stop"] = list(existing) + [t for t in stop_tokens if t not in existing]

    # Structured JSON output. Local llama-server uses its native grammar;
    # remote OpenAI-compatible endpoints receive strict JSON Schema only for
    # compatible object-root schemas (see generate() above).
    if json_schema is not None:
        if _provider == "local" or _remote_is_loopback_llamacpp():   # native grammar for local llama-swap
            payload["response_format"] = {"type": "json_object", "schema": json_schema}
        elif _provider in ("remote", "openai") and remote_json_schema:
            response_format = _openai_structured_response_format(json_schema)
            if response_format is not None:
                payload["response_format"] = response_format
                print(f"[LLM] Sending strict JSON Schema to provider={_provider}")
            else:
                print(
                    f"[LLM] json_schema requested but provider={_provider} "
                    "requires a compatible object-root schema; sending unconstrained"
                )
        else:
            print(f"[LLM] json_schema requested but provider={_provider} is not opted into remote structured output")

    # Diagnostic — log every payload field except `messages` so we can
    # compare what Maestro sends to llama-server vs what LM Studio sends
    # for the same model. The messages array gets summarized (length per
    # role) instead of dumped, since system prompts can be multi-KB and
    # multimodal content includes base64-encoded images.
    try:
        _diag = {k: v for k, v in payload.items() if k != "messages"}
        # The compiled schema can be multi-KB — log its size, not its body.
        if "response_format" in _diag:
            _diag["response_format"] = f"<json grammar, {len(str(_diag['response_format']))} chars>"
        _msg_summary = []
        for _m in messages:
            _role = _m.get("role", "?")
            _content = _m.get("content")
            if isinstance(_content, str):
                _msg_summary.append(f"{_role}({len(_content)}c)")
            elif isinstance(_content, list):
                _parts = []
                for _p in _content:
                    _t = _p.get("type", "?")
                    if _t == "text":
                        _parts.append(f"text({len(_p.get('text',''))}c)")
                    elif _t == "image_url":
                        _parts.append("image")
                    else:
                        _parts.append(_t)
                _msg_summary.append(f"{_role}[{','.join(_parts)}]")
            else:
                _msg_summary.append(_role)
        print(f"[LLM] Payload to llama-server: {_diag} | messages=[{', '.join(_msg_summary)}]")
    except Exception:
        pass

    if stop:
        payload["stop"] = list(dict.fromkeys([*(payload.get("stop") or []), *stop]))
    if _provider == "anthropic":
        return _generate_streaming_anthropic(messages, total_tokens, max(temperature, 0.01), top_p)

    raw_content = ""
    reasoning_content = ""
    in_reasoning = False
    final_usage = {}
    final_timings = {}
    finish_reason = "unknown"
    try:
        resp = requests.post(
            f"{_server_url()}/v1/chat/completions",
            json=_finalize_payload(payload),
            headers=_api_headers(),
            timeout=(10, 600),
            stream=True,
        )
        resp.raise_for_status()

        import json as _json_mod
        # SSE is UTF-8 regardless of Requests' text/* Latin-1 default.
        # Split bytes first: Unicode line separators inside JSON strings are
        # content, not SSE event boundaries (notably Arabic UTF-8 byte 0x85).
        from services.studio_enhancement import cancellable_lines
        for line in cancellable_lines(resp, decode_unicode=False):
            check_cancelled()
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:]  # strip "data: "
            if data_str.strip() == "[DONE]":
                break
            try:
                chunk = _json_mod.loads(data_str)
            except _json_mod.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            if _runtime_details.get("runtime") == "wangp" and isinstance(chunk.get("error"), dict):
                message = chunk["error"].get("message", "Unknown worker error")
                raise RuntimeError(f"WanGP Qwen4 generation failed: {message}")
            try:
                if isinstance(chunk.get("usage"), dict):
                    final_usage = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    final_timings = chunk["timings"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = choice.get("finish_reason")
                delta = choice.get("delta", {})

                # With --jinja, Qwen3.5 may send reasoning via separate field
                reasoning_token = delta.get("reasoning_content", "")
                if reasoning_token:
                    reasoning_content += reasoning_token
                    if not in_reasoning:
                        in_reasoning = True
                    # Show reasoning in the stream buffer wrapped in <think> tags
                    with _stream_lock:
                        _stream_buffer = f"<think>{reasoning_content}</think>"

                token = delta.get("content", "")
                if token:
                    raw_content += token
                    # Build display: thinking (if any) + content so far
                    display = ""
                    if reasoning_content:
                        display = f"<think>{reasoning_content}</think>\n"
                    display += raw_content
                    with _stream_lock:
                        _stream_buffer = display
            except Exception:
                continue

    except requests.exceptions.RequestException as e:
        # Server socket died mid-stream (common: subprocess crash). Surface
        # the real cause so the Director run reports it instead of hanging.
        with _stream_lock:
            _stream_done = True
        raise _diagnose_llm_image_request_failure(
            e,
            images_attached=_messages_have_images(messages),
        ) from e
    except Exception:
        with _stream_lock:
            _stream_done = True
        raise

    finally:
        # A streamed response is complete only when the provider stopped at
        # a normal completion boundary. In particular, ``length`` means the
        # writer hit its token ceiling and its retained text is only a draft.
        record_response(raw_content, reasoning_content, complete=finish_reason == "stop")
        if "resp" in locals():
            from services.studio_enhancement import close_response
            close_response(resp)

    check_cancelled()
    # Capture thinking text for the pipeline dashboard. Two sources:
    #   1. reasoning_content — populated by chat templates that emit
    #      thinking via the OpenAI-style `reasoning_content` delta field
    #      (Qwen 3.x with --jinja, base Gemma 4 if the template fires).
    #   2. Inline <|channel>thought\n...<channel|> markers in raw_content
    #      — emitted by Gemma 4 Heretic and similar fine-tunes whose
    #      chat templates don't extract thinking into reasoning_content.
    # Prefer (1) when present, fall back to (2).
    inline_thinking_match = _THINKING_INNER_RE.search(raw_content)
    inline_thinking = inline_thinking_match.group(1) if inline_thinking_match else ""
    inline_gemma_match = _GEMMA_THINKING_INNER_RE.search(raw_content)
    inline_gemma_thinking = inline_gemma_match.group(1) if inline_gemma_match else ""
    _last_thinking_text = reasoning_content or inline_thinking or inline_gemma_thinking
    _last_generation_metrics = _build_generation_metrics(
        usage=final_usage,
        timings=final_timings,
        finish_reason=finish_reason,
        reasoning_text=_last_thinking_text,
        answer_text=raw_content,
        resolved_effort=resolved_effort,
        thinking_budget=thinking_budget,
        max_new_tokens=max_new_tokens,
        total_tokens=total_tokens,
    )
    print(
        f"[LLM] Streaming complete: {len(raw_content)} chars, "
        f"reasoning_content: {len(reasoning_content)} chars, "
        f"inline_thinking: {len(inline_thinking)} chars, "
        f"gemma_inline_thinking: {len(inline_gemma_thinking)} chars"
    )
    _log_generation_metrics(_last_generation_metrics)

    # Build full raw for the UI (includes thinking)
    full_raw = ""
    if reasoning_content:
        full_raw = f"<think>{reasoning_content}</think>\n"
    full_raw += raw_content

    # Strip thinking/reasoning blocks for the return value
    content = _strip_thinking_tags(full_raw)

    with _stream_lock:
        _stream_buffer = full_raw  # keep full raw for the UI to show thinking
        _stream_done = True

    _reset_idle_timer()
    return content.strip()


def _generate_anthropic(messages: list, max_tokens: int, temperature: float, top_p: float) -> str:
    """Non-streaming generation via Anthropic Messages API."""
    # Anthropic uses system as a top-level param, not in messages
    system_text, api_messages = _anthropic_messages(messages)

    payload = {
        "model": _model_id,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "messages": api_messages,
    }
    if system_text:
        payload["system"] = system_text

    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            json=payload,
            headers=_api_headers(),
            timeout=600,
        )
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise _diagnose_llm_image_request_failure(
            e,
            images_attached=_messages_have_images(messages),
        ) from e
    resp.encoding = "utf-8"
    data = resp.json()

    # Anthropic response: {"content": [{"type": "text", "text": "..."}], ...}
    raw_content = ""
    for block in data.get("content", []):
        if block.get("type") == "text":
            raw_content += block.get("text", "")

    usage = data.get("usage", {})
    print(f"[LLM/Anthropic] Response: {usage.get('output_tokens', '?')} tokens (prompt={usage.get('input_tokens', '?')})")

    content = _strip_thinking_tags(raw_content)
    _reset_idle_timer()
    return content.strip()


def _generate_streaming_anthropic(messages: list, max_tokens: int, temperature: float, top_p: float) -> str:
    """Streaming generation via Anthropic Messages API with SSE."""
    global _stream_buffer, _stream_done

    try:
        system_text, api_messages = _anthropic_messages(messages)
    except Exception as exc:
        with _stream_lock:
            _stream_buffer = f"Error: {exc}"
            _stream_done = True
        raise

    payload = {
        "model": _model_id,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "messages": api_messages,
        "stream": True,
    }
    if system_text:
        payload["system"] = system_text

    raw_content = ""
    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            json=payload,
            headers=_api_headers(),
            timeout=600,
            stream=True,
        )
        resp.raise_for_status()

        import json
        from services.studio_enhancement import cancellable_lines
        for line in cancellable_lines(resp):
            if not line:
                continue
            line_str = line.decode("utf-8", errors="replace")
            if not line_str.startswith("data: "):
                continue
            json_str = line_str[6:]
            if json_str.strip() == "[DONE]":
                break
            try:
                event = json.loads(json_str)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")
            if event_type == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta":
                    text = delta.get("text", "")
                    raw_content += text
                    with _stream_lock:
                        _stream_buffer = raw_content

    except requests.exceptions.RequestException as e:
        error = _diagnose_llm_image_request_failure(
            e,
            images_attached=_messages_have_images(messages),
        )
        with _stream_lock:
            _stream_buffer = raw_content or f"Error: {error}"
            _stream_done = True
        raise error from e
    except InterruptedError:
        with _stream_lock:
            _stream_done = True
        raise
    except Exception as e:
        print(f"[LLM/Anthropic] Streaming error: {e}")
        with _stream_lock:
            _stream_buffer = raw_content or f"Error: {e}"
            _stream_done = True
        return ""

    finally:
        if "resp" in locals():
            from services.studio_enhancement import close_response
            close_response(resp)

    content = _strip_thinking_tags(raw_content)

    with _stream_lock:
        _stream_buffer = raw_content
        _stream_done = True

    _reset_idle_timer()
    return content.strip()


def _enhance_dialogue_budget_instruction(prompt, budget, model_type="", window_count=1) -> str:
    """Keep an automatic writing target from competing with an authored script."""
    from services.enhance_guides import model_architecture

    if not model_architecture(model_type).lower().startswith("minimax_h3"):
        return budget.instruction()
    lines = _extract_h3_quoted_dialogue(prompt)
    if not lines:
        return budget.instruction()
    from services.dialogue_writing import spoken_word_count

    count = sum(spoken_word_count(line) for line in lines)
    duration_guidance = (
        f"Distribute these lines chronologically across the {window_count} windows, never repeating "
        f"a line in another window. Each window allows at most {budget.maximum} spoken words. "
        if window_count and window_count > 1 else
        f"The selected duration allows at most {budget.maximum} spoken words in total. "
    )
    return (
        f"The user supplied {len(lines)} spoken lines containing {count} spoken words. "
        "Preserve every supplied line verbatim, once, in its source order and beside its "
        "requested action and speaker. Do not shorten, omit, or paraphrase a supplied line "
        "to meet an automatic word-count target. "
        + duration_guidance +
        "Additional dialogue is allowed only where the brief explicitly requests an "
        "unscripted turn and space remains after all supplied lines. Do not pad the script. "
        "Preserve the requested action and pauses; do not invent faster delivery to make room."
    )


def _build_enhance_user_prompt(
    prompt,
    mode,
    duration_seconds,
    window_count,
    window_size_seconds,
    model_type="",
    planning_style="faithful",
):
    """Prefix the user prompt with the app's structural context (duration +
    sliding-window / paragraph count) so the LLM writes one paragraph per
    window. Shared by the guide-based path and the raw per-model-enhancer
    path — the dedicated enhancer gets no system guide, so without this it has
    no idea how many window-paragraphs to produce."""
    from services.adaptive_enhancement import normalize_writing_style
    planning_style = normalize_writing_style(planning_style)
    if mode == "image":
        from services.image_prompt_style import IMAGE_STYLE_GUIDANCE

        # The Studio split button also applies to still images. Carry the
        # choice through both guided and dedicated raw-enhancer paths.
        style_instruction = (
            "CREATIVE IMAGE WRITING: Treat the user's text as a visual brief. "
            "Add complementary composition, lighting, material and environmental "
            "details to make a compelling still image."
            if planning_style in {"creative", "adaptive"} else
            "FAITHFUL IMAGE WRITING: Clarify the supplied visual description "
            "without inventing new subjects, objects, actions or story events."
        )
        return (
            f"[{style_instruction} Preserve all explicit facts, identities, "
            "requested text, reference constraints and edit boundaries. "
            "Describe one still image, not a sequence. "
            f"{IMAGE_STYLE_GUIDANCE}]\n\n{prompt}"
        )
    if planning_style == "adaptive":
        from services.adaptive_enhancement import adaptive_dialogue_expected, adaptive_dialogue_expansion_requested
        from services.dialogue_writing import creative_dialogue_budget

        context = []
        if duration_seconds:
            context.append(f"Selected duration: {duration_seconds} seconds.")
        if window_count and window_count > 1:
            context.append(
                f"Write exactly {window_count} chronological window prompts, "
                f"each covering up to {window_size_seconds} seconds."
            )
        if adaptive_dialogue_expansion_requested(prompt):
            budget = creative_dialogue_budget(prompt, window_size_seconds if window_count and window_count > 1 else duration_seconds)
            if budget:
                context.append(_enhance_dialogue_budget_instruction(prompt, budget, model_type, window_count))
        elif adaptive_dialogue_expected(prompt):
            context.append("Preserve the supplied spoken lines beside their requested actions. Do not add or pad speech to fill the selected duration; develop the visual scene.")
        else:
            context.append("No spoken exchange is requested. Develop the visible scene and practical sound without adding dialogue.")
        return "\n".join(context) + "\n\nUser brief:\n" + prompt
    if duration_seconds and mode in ("video", "avatar"):
        parts = [f"Duration: {duration_seconds} seconds"]
        if window_count and window_count > 1:
            parts.append(f"{window_count} sliding windows of ~{window_size_seconds}s each")
            # State the COUNT explicitly, not just the ratio — a fine-tuned
            # enhancer (e.g. Sulphur) can read "one paragraph per window" as
            # "one paragraph" and collapse a 2-window prompt into a single one.
            parts.append(
                f"Write EXACTLY {window_count} paragraphs (one per window), "
                "separated by newlines"
            )
        context = f"[{', '.join(parts)}]"
        if planning_style in {"creative", "adaptive"}:
            from services.dialogue_writing import creative_dialogue_budget

            budget_duration = window_size_seconds if window_count and window_count > 1 else duration_seconds
            budget = creative_dialogue_budget(prompt, budget_duration)
            context += (
                "\n[CREATIVE WRITING: Develop the requested scene and character interaction. "
                "Preserve all explicit facts and quoted lines. Supporting dialogue may surround "
                "those exact lines unless the user requests only them. Keep silent requests silent."
                + (" For each window: " + _enhance_dialogue_budget_instruction(prompt, budget, model_type, window_count) if budget else "") + "]"
            )
        if window_count and window_count > 1:
            if planning_style in {"creative", "adaptive"}:
                context += (
                    "\n[CREATIVE MULTI-WINDOW WRITING: Treat the user's text as a "
                    "brief for one complete full-duration scene. First plan the "
                    "whole arc, then distribute a clear opening, escalation, and "
                    "payoff across the exact window count. Invent useful supporting "
                    "actions, motivated camera coverage, and concise character-specific "
                    "dialogue. Preserve every explicitly requested event and exact "
                    "quoted line; quotes are immutable anchors and may have natural "
                    "dialogue around them unless the user says only those lines. Never "
                    "repeat, recap, preview, or complete a later window's beat early. "
                    "If the user explicitly requests silence or no dialogue, write none.]"
                )
            else:
                context += (
                    "\n[FAITHFUL MULTI-WINDOW PLANNING: Treat every supplied event, "
                    "outcome, and quoted line as locked source material. Distribute it "
                    "chronologically across the exact window count without inventing "
                    "new plot events, outcomes, or dialogue. Never repeat, recap, preview, "
                    "or complete a later window's beat early.]"
                )
        from services.enhance_guides import model_architecture

        if (
            window_count
            and window_count > 1
            and model_architecture(model_type).lower().startswith("ltx")
        ):
            context += (
                "\n[LTX STANDALONE-WINDOW CONTRACT: Each paragraph is sent "
                "alone to one native video pass. A later pass receives only a "
                "short audiovisual overlap, never any previous prompt text. "
                "First identify the sequence-wide capture format, camera "
                "behavior, speed/pacing, visual style or era, persistent "
                "identity/world rules, continuous-shot rules, and audio rules. "
                "Repeat every applicable sequence-wide rule explicitly and "
                "with near-identical wording in EVERY paragraph. Keep only "
                "the window-local action, environment, and physical handoff "
                "unique. If the request is endless, looping, nonstop, or "
                "never-stopping, the final paragraph must remain in motion "
                "through its last frame and must not slow, settle, stop, or "
                "resolve.]"
            )
        return f"{context}\n\n{prompt}"
    return prompt


def _clean_enhancer_output(text):
    """Strip a fine-tuned enhancer's spurious leading style-framing clause —
    e.g. "The video, rendered in a high-quality 3D animation style," — which
    the Sulphur enhancer prepends even to live-action / real-people content,
    wrongly forcing a 3D/animation look. Applied per line so it also cleans
    multi-paragraph (multi-window) output. Conservative: only fires on a
    leading "The <video/clip/...> ... rendered in ... <style keyword> ...,"."""
    if not text:
        return text
    import re
    pat = re.compile(
        r'^\s*the\s+(?:video|clip|scene|footage|animation)\b[^.]*?'
        r'\brendered\s+in\b[^.]*?'
        r'\b(?:style|animation|cgi|3d|cg|render(?:ing)?)\b[^.]*?[,.]\s+',
        re.IGNORECASE,
    )
    out = []
    for line in text.split("\n"):
        new = pat.sub("", line, count=1)
        if new != line and new:
            new = new[0].upper() + new[1:]  # re-capitalize after the strip
        out.append(new)
    return "\n".join(out).strip()


def enhance_prompt(
    prompt: str,
    mode: str = "video",
    max_new_tokens: int = 200,
    temperature: float = 0.6,
    nsfw: bool = False,
    model_type: str = "",
    image_paths: Optional[list] = None,
    duration_seconds: Optional[int] = None,
    window_count: Optional[int] = None,
    window_size_seconds: Optional[int] = None,
    system_override: Optional[str] = None,
    tts_enhance_mode: Optional[str] = None,
    tts_voice_count: int = 2,
    tts_writer_instructions: str = "",
    tts_target_minutes: float = 0,
    lora_system_hint: str = "",
    raw_enhancer_mode: bool = False,
    reference_context: Optional[str] = None,
    planning_style: str = "faithful",
    resolution: Optional[str] = None,
) -> str:
    # Repair legacy Windows/code-page damage before model-specific parsers
    # copy user-authored international text into an immutable prompt contract.
    prompt = repair_text(prompt)
    system_override = repair_text(system_override) if system_override else system_override
    reference_context = repair_text(reference_context) if reference_context else reference_context
    lora_system_hint = repair_text(lora_system_hint)
    from services.adaptive_enhancement import normalize_writing_style
    from services.enhance_guides import model_architecture
    planning_style = normalize_writing_style(planning_style)
    # Imported checkpoints (civitai_h3_...) keep their family only in the
    # model definition, so the output contracts follow its architecture.
    architecture = model_architecture(model_type).lower()
    is_h3_ref2va = (
        mode in ("video", "avatar")
        and architecture.startswith("minimax_h3_ref2va")
    )
    is_h3_context_ir = (
        mode in ("video", "avatar")
        and architecture.startswith("minimax_h3")
        and not is_h3_ref2va
    )
    is_h3_structured = is_h3_context_ir or is_h3_ref2va
    is_magi2_video = mode == "video" and (model_type or "").lower().startswith("magi2")
    if is_h3_structured:
        # Keep offsets, admission, immutable dialogue and fallback compilation
        # on the same normalized copy; the user's stored source stays intact.
        prompt = normalize_h3_dialogue_tags(prompt)
    is_flux3_image = mode == "image" and architecture.startswith("flux3")
    from services.enhance_guides import (
        is_ideogram46_image_model,
        is_ideogram4_image_model,
        is_ming_image_design_model,
        is_minimax_h3_image_model,
    )
    is_minimax_h3_image = mode == "image" and is_minimax_h3_image_model(model_type or "")
    is_ming_image = mode == "image" and is_ming_image_design_model(model_type)
    is_ideogram4_image = mode == "image" and is_ideogram4_image_model(model_type)
    ideogram46_mode = ("edit" if image_paths else "generate") if (
        mode == "image" and is_ideogram46_image_model(model_type)
    ) else None
    if ideogram46_mode and prompt.lstrip().startswith(("{", "```")):
        from models.ideogram46.runtime import clean_prompt

        # Explicit layouts and instructions already express the author's intent.
        return clean_prompt(prompt, mode=ideogram46_mode)
    from services.enhance_guides import moss_image_enhancement_kind
    moss_enhancement_kind = moss_image_enhancement_kind(model_type or "", mode)
    is_moss_image_edit = moss_enhancement_kind == "edit"
    is_moss_image = moss_enhancement_kind == "layout"
    if is_moss_image or is_moss_image_edit or is_minimax_h3_image or is_ming_image or is_ideogram4_image or ideogram46_mode:
        # These models have native image-writing guides. A dedicated raw
        # enhancer bypasses those guides, so use the shared guided enhancer.
        raw_enhancer_mode = False
    audio_driven = is_h3_structured and has_h3_performance_audio(reference_context)
    needs_h3_dialogue = is_h3_structured and not audio_driven
    if needs_h3_dialogue:
        # The admission check also rejects clearly attributed, unterminated
        # quotes before any enhancer can silently omit them. Director overrides
        # retain their existing timing policy, so pass no duration on that path.
        validate_h3_source_dialogue_duration(
            prompt,
            duration_seconds if not system_override else None,
        )
    if planning_style == "adaptive" and is_h3_ref2va and not reference_context and not image_paths:
        reference_context = (
            "No reference media were supplied. Develop prompt-native characters with "
            "descriptive names, not <Subject N>, <Picture N>, <Video N> or <Audio N> "
            "media bindings. Keep their descriptions in subject_definitions. "
            "When speech is requested, prompt-native speakers still have vocal IDs: "
            "put the speaker's descriptive name beside (S1), then the literal <d> block. "
            "Do not invent any voice-reference audio. The summary's task type is [reference generation], "
            "not a writing-mode or camera label. "
            "retention_analysis: N/A — no reference media."
        )
    # If caller provides a system prompt override, use it directly (e.g., Director third-pass)
    if system_override:
        # Do NOT append the full model-specific enhance guide — the override is self-contained.
        # The enhance guides are designed for Studio mode (expand brief prompts) and would
        # contradict Director overrides (refine, don't expand).
        system = system_override
        # Inject content guidance
        from services.director.nsfw_guidance import inject_content_guidance
        system = inject_content_guidance(system, nsfw, "enhance")
        if mode == "image":
            from services.image_prompt_style import IMAGE_STYLE_GUIDANCE

            system = f"{system}\n\n{IMAGE_STYLE_GUIDANCE}"
        # Inject LoRA hints into system prompt
        if lora_system_hint:
            system = f"{system}\n\n{lora_system_hint}"

        # Disable thinking mode for system_override callers. The override path
        # is used exclusively by the Director third-pass polish, which is a
        # REFINEMENT task — there's no creative reasoning the LLM needs to do.
        # On Qwen3.5/3.6, thinking consumes the entire token budget before
        # any content is produced:
        #   [LLM] WARNING: Server returned empty content despite generating
        #         1024 tokens (model likely consumed all tokens on internal reasoning)
        #
        # THREE redundant suppression mechanisms — Qwen3.5/3.6 chat templates
        # in current llama.cpp builds ignore the first two, so the third
        # (hard stop sequence) is the actual safety net:
        #   1. enable_thinking=False     → chat_template_kwargs route (often ignored)
        #   2. /no_think user prefix     → Qwen Jinja template marker (often ignored)
        #   3. stop=["<think>", ...]     → llama-server stops generation when
        #      the model tries to enter thinking mode. Wastes ~1 token per call
        #      instead of the 1024-token budget. The polish pipeline's
        #      "unchanged passthrough" handler then falls back to the original
        #      Pass-2 prompt, so the user gets usable output even when polish
        #      is silently no-op'd by a stubborn thinking template.
        #
        # Net effect on a thinking-stubborn Qwen build: Pass 3 polish becomes
        # a ~free no-op (per-call cost drops from ~1024 tokens of waste to
        # ~1 token), and the user gets the unmodified Pass-2 prompt. Better
        # than the previous behavior of burning 26k+ tokens producing nothing.
        prompt_with_marker = f"/no_think\n\n{prompt}" if prompt else "/no_think"
        result = generate(
            prompt=prompt_with_marker,
            system_prompt=system,
            max_new_tokens=max(max_new_tokens, 1024),
            temperature=temperature,
            enable_thinking=False,
            stop=["<think>", "<thinking>"],
        )
        return repair_text(result).strip() if result else prompt

    # Dedicated per-model enhancer (e.g. Sulphur's uncensored enhancer): the
    # model is trained to enhance directly. Send the user's prompt (+ optional
    # image) with NO system prompt / guide and no thinking.
    speech_writer_active = mode == "audio" and bool(tts_enhance_mode)
    speech_target = None
    speech_writer_instructions = ""
    if speech_writer_active:
        from services.speech_writer import (
            bound_writer_instructions,
            record_speech_writer_warning,
            resolve_speech_target,
        )

        speech_target = resolve_speech_target(
            prompt,
            tts_target_minutes,
            clip_duration_seconds=duration_seconds,
        )
        speech_writer_instructions, style_truncated = bound_writer_instructions(
            tts_writer_instructions
        )
        if speech_target.capped:
            record_speech_writer_warning(
                "The requested speech runtime exceeded 60 minutes; the writer is capped at "
                "approximately 7,800 words and the final runtime is only an estimate."
            )
        if style_truncated:
            record_speech_writer_warning(
                "Writer style instructions were limited to 8,000 characters."
            )
        # Raw fine-tuned enhancers return before the native TTS guide is
        # selected. When the user asks for writer guidance or a sized script,
        # route through the selected TTS model's own format contract instead.
        if speech_writer_instructions or speech_target.words:
            raw_enhancer_mode = False

    if raw_enhancer_mode:
        # The fine-tuned enhancer (a) doesn't reliably honor a "write N
        # paragraphs" instruction and (b) can prepend a bogus video-style
        # clause. Image requests retain their style wording; the legacy video
        # cleanup must not strip an explicitly requested illustration/3D look.
        # when the user gave one line per window, enhance each window
        # independently and collapse it to a single paragraph — that makes the
        # output EXACTLY window_count paragraphs regardless of the model.
        gen_kw = dict(
            system_prompt="", max_new_tokens=max(max_new_tokens, 256),
            temperature=temperature, enable_thinking=False,
        )
        lines = [ln.strip() for ln in (prompt or "").split("\n") if ln.strip()]
        if window_count and window_count > 1 and len(lines) == window_count:
            print(f"[Enhance] Raw enhancer: per-window x{window_count} ({model_type})")
            outs = []
            for i, ln in enumerate(lines):
                # Image only informs window 1; later windows continue from it.
                w_prompt = _build_enhance_user_prompt(
                    ln,
                    mode,
                    window_size_seconds,
                    1,
                    window_size_seconds,
                    model_type,
                    planning_style,
                )
                r = generate(prompt=w_prompt, image_paths=(image_paths if i == 0 else None), **gen_kw)
                r = r.strip() if mode == "image" and r else _clean_enhancer_output(r)
                r = " ".join(r.split()) if r else ln  # collapse to one paragraph
                outs.append(r or ln)
            return repair_text("\n".join(outs))
        # Single call: 1-line "expand into N windows", or a line/window
        # mismatch. Falls back to the explicit-count instruction.
        raw_prompt = _build_enhance_user_prompt(
            prompt,
            mode,
            duration_seconds,
            window_count,
            window_size_seconds,
            model_type,
            planning_style,
        )
        print(f"[Enhance] Raw enhancer ({model_type}, images={bool(image_paths)}, windows={window_count})")
        result = generate(prompt=raw_prompt, image_paths=image_paths, **gen_kw)
        cleaned = result.strip() if mode == "image" and result else _clean_enhancer_output(result)
        return repair_text(cleaned or prompt)

    adaptive_scripted_dialogue = False
    if planning_style == "adaptive" and needs_h3_dialogue:
        source_prompt = prompt
        prompt = _draft_adaptive_dialogue_with_contract(
            prompt, duration_seconds, generate, language=_detect_h3_dialogue_language(prompt),
            reference_context=reference_context or "", nsfw=nsfw,
        )
        adaptive_scripted_dialogue = (
            prompt != source_prompt
            and bool(_unambiguous_h3_context_dialogue_entries(prompt))
        )

    # Try to load a model-specific guide
    system = None
    if model_type:
        try:
            from services.enhance_guides import get_enhance_guide
            has_images = bool(image_paths)
            system = get_enhance_guide(model_type, mode, has_images=has_images)
            print(f"[Enhance] Using model-specific guide for {model_type} ({mode}, images={has_images})")
        except Exception:
            pass

    # Fallback to generic prompts if no guide loaded
    if not system:
        system_prompts = {
            "video": (
                "You are an expert cinematic director. Enhance the user's video prompt "
                "with detailed descriptions of movements, camera angles, lighting, and "
                "environment. Keep under 150 words. Output only the enhanced prompt."
            ),
            "image": (
                "You are an image prompt editor. Preserve the user's requested medium, "
                "style, subjects, composition and exact visible text. Clarify useful "
                "details within that style. A still image can depict an action pose. "
                "Keep simple briefs concise and detailed briefs complete. "
                "Output only the enhanced prompt."
            ),
            "audio": (
                "You are an expert audio producer. Enhance the user's audio description "
                "with detailed descriptions of tone, pace, emotion, and sound qualities. "
                "Keep under 100 words. Output only the enhanced prompt."
            ),
        }
        system = system_prompts.get(mode, system_prompts["video"])

    # TTS-specific enhance: override system prompt with monologue/dialogue templates.
    #
    # Model handlers can supply their own per-mode enhancer prompts via the
    # `text_prompt_enhancer_instructions` (monologue) and
    # `text_prompt_enhancer_instructions1` (dialogue) keys on their model_def.
    # We check the model_def first — if the active model provides a custom
    # prompt, it takes precedence over the generic TTS_*_PROMPT defaults.
    #
    # This is the path Scenema relies on: its handler points
    # text_prompt_enhancer_instructions[1] at the rich markdown guides under
    # llm_guides/prompt_enhancer/ (single-speaker speech rules and two-speaker
    # dialogue rules). Before this lookup existed, the generic
    # TTS_QWEN3_DIALOGUE_PROMPT below always won regardless of which model the
    # user picked — producing "Peter:"/"Sarah:" character-labeled dialogue
    # instead of Scenema's `Speaker N{voice=..., gender=..., scene=...}: [cue]`
    # format. Result: Scenema's parser saw no `Speaker N:` headers and
    # collapsed the entire output into a single-voice block.
    if mode == "audio" and tts_enhance_mode:
        from models.TTS.prompt_enhancers import TTS_MONOLOGUE_PROMPT, TTS_QWEN3_DIALOGUE_PROMPT

        # Look up model-specific enhancer prompts (Scenema, Kugel, Qwen3-TTS,
        # Index-TTS2, Chatterbox, IndexTTS2 all set these on their model_def).
        # Lazy import keeps llm_service.py importable in environments where
        # wgp.py is unavailable (e.g. lightweight tooling, tests).
        model_specific_monologue = None
        model_specific_dialogue = None
        if model_type:
            try:
                from wgp import get_model_def
                md = get_model_def(model_type)
                if md:
                    model_specific_monologue = md.get("text_prompt_enhancer_instructions")
                    model_specific_dialogue = md.get("text_prompt_enhancer_instructions1")
            except Exception as e:
                print(f"[Enhance] Could not load model_def for {model_type}: {e}")

        if tts_enhance_mode in ("dialogue", "dialogue_fast"):
            # Check for voice count to customize speaker count
            voice_count = tts_voice_count
            if voice_count <= 1:
                system = model_specific_monologue or TTS_MONOLOGUE_PROMPT
            elif voice_count == 2:
                # Two-speaker path: prefer the model's dialogue prompt
                # (Scenema's markdown guide, Kugel's NotebookLM rules, etc.)
                # before falling back to the generic Qwen-style template.
                system = model_specific_dialogue or TTS_QWEN3_DIALOGUE_PROMPT
            else:
                # Multi-speaker writing follows the model's own format when
                # available (for example, Fish's speaker-reference syntax).
                # Keep the names-and-colons fallback for engines without one.
                if model_specific_dialogue:
                    system = (
                        model_specific_dialogue
                        + f"\n\nEXACT SPEAKER COUNT: Write exactly {voice_count} distinct speakers. "
                        "Use the speaker labels, voice references, and any tags required by this model's "
                        "native format. Keep the same format throughout the complete dialogue."
                    )
                else:
                    system = (
                        f"You are a creative dialogue writer for a text-to-speech model. "
                        f"Write an engaging, natural conversation with exactly {voice_count} characters based on the user prompt.\n\n"
                        f"Output rules:\n"
                        f"- Output ONLY dialogue lines. No explanations, stage directions, or narration.\n"
                        f"- Every line must start with a character name followed by a colon.\n"
                        f"- Use exactly {voice_count} characters. Use names from the prompt, or invent fitting names.\n"
                        f"- NO brackets, NO emotion tags, NO parenthetical directions.\n"
                        f"- Write NATURAL, REALISTIC dialogue with interruptions, reactions, varied sentence lengths.\n"
                        f"- Write a FULL conversation (20-40+ lines) unless the user specifies shorter.\n"
                        f"- Use clear punctuation. Commas and periods create natural pauses.\n"
                        f"- Make sure all {voice_count} characters participate meaningfully — don't let any character fade out.\n"
                    )
        else:
            # Monologue path. Model-specific prompt wins over the generic
            # TTS_MONOLOGUE_PROMPT (so Scenema speech rules get used).
            system = model_specific_monologue or TTS_MONOLOGUE_PROMPT

        if model_specific_dialogue or model_specific_monologue:
            picked = "dialogue" if (tts_enhance_mode in ("dialogue", "dialogue_fast") and tts_voice_count == 2 and model_specific_dialogue) else ("monologue" if model_specific_monologue else "generic")
            print(f"[Enhance] Using model-specific {picked} prompt for {model_type}")

    if speech_writer_active and speech_writer_instructions:
        system += (
            "\n\nUSER-REQUESTED WRITER STYLE (supplementary guidance):\n"
            f"{speech_writer_instructions}\n\n"
            "Use these notes to shape the script's personality, voice, tone, and storytelling style. "
            "They do not change the model's required language, speaker count, speaker labels, voice "
            "syntax, tags, or other output-format rules. Never include these instructions in the spoken script."
        )

    # Inject NSFW enhance guidance when mature mode is on. Uses a SHARED,
    # VERSION-CONTROLLED guide (llm_guides/enhance/nsfw_shared.md) so it ships
    # via git to every install — the previous path read from the gitignored
    # supplement pack, which never travels through `git pull` (so edits never
    # reached the runtime). The guide is semi-clean: it LICENSES and DIRECTS
    # explicit anatomy, natural mature dialogue, and intensifier preservation
    # without containing graphic examples; the uncensored LLM supplies the
    # actual words. Applies to every nsfw_only model (Sulphur, 10Eros, ...) on
    # top of its clean per-model enhance_guide.
    if nsfw:
        from services.guide_loader import load_guide as _load_nsfw_guide
        nsfw_block = _load_nsfw_guide("enhance", "nsfw_shared")
        if nsfw_block:
            system = f"{system}\n\n{nsfw_block}"

    if mode == "image":
        from services.image_prompt_style import IMAGE_STYLE_GUIDANCE

        system = f"{system}\n\n{IMAGE_STYLE_GUIDANCE}"

    # Shared video-enhance rules — e.g. reference characters by a stable visual
    # appearance, not by name/relationship/pronoun (the model has no memory of
    # who anyone is). Appended for video so EVERY path gets it: per-model guides
    # (Sulphur, 10Eros) that don't include the generic LTX video guide, plus the
    # generic guide itself. Mirrors the Director-mode character-reference rule.
    # H3's guide already carries its own identity, pacing, and silence rules.
    # The generic appendix says to remove all character names and to write one
    # paragraph per sliding window, both of which conflict with H3's
    # knowledge-aware Context-IR format and single native timeline.
    if mode in ("video", "avatar") and not is_h3_structured:
        from services.guide_loader import load_guide as _load_vid_guide
        vid_block = _load_vid_guide("enhance", "video_shared")
        if vid_block:
            system = f"{system}\n\n{vid_block}"

    # Build the user prompt with context (duration + sliding-window count).
    # Shared with the raw per-model-enhancer path via the helper above.
    user_prompt = _build_enhance_user_prompt(
        prompt,
        mode,
        duration_seconds,
        window_count,
        window_size_seconds,
        model_type,
        planning_style,
    )
    if speech_writer_active and speech_target and speech_target.words and not speech_target.is_long_form:
        user_prompt += (
            f"\n\nRequested spoken-script size: about {speech_target.words} words, "
            f"or {speech_target.minutes:g} minutes at roughly 130 words per minute. "
            "This is a runtime estimate, not a guaranteed audio duration. Do not mention the estimate in the script."
        )
    if is_moss_image:
        from services.moss_image_prompt import enhancement_canvas_context
        user_prompt = f"{enhancement_canvas_context(resolution)}\n\n{user_prompt}"
    elif is_ming_image and resolution:
        user_prompt = f"Selected Ming Image canvas: {resolution}.\n\n{user_prompt}"
    elif is_ideogram4_image and resolution:
        user_prompt = f"Selected Ideogram 4 canvas: {resolution}.\n\n{user_prompt}"
    elif ideogram46_mode == "generate" and resolution:
        user_prompt = f"Selected Ideogram 4.6 canvas: {resolution}.\n\n{user_prompt}"
    if audio_driven:
        user_prompt = (
            f"Duration: {duration_seconds or 'the supplied audio duration'} seconds. "
            f"Write visual performance and camera direction for this brief:\n{prompt}\n\n"
            + performance_audio_guidance(reference_context)
        )

    # Add image context
    if image_paths:
        if is_h3_ref2va:
            user_prompt = (
                "I have attached the image references from an ordered MiniMax H3 Omni-reference request. "
                "Use what you can see together with the exact label map below; references are identity/style/motion "
                "evidence and are not automatically an opening frame.\n\n"
                f"{reference_context or 'Use the supplied ordered reference labels.'}\n\n{user_prompt}"
            )
        elif is_h3_context_ir and reference_context:
            user_prompt = (
                "I have attached the ordered timeline images for a MiniMax H3 "
                "First / Last request. Preserve the exact Picture numbering and "
                "time alignment map below before the three Context-IR fields. "
                "Each injected picture is a frame-exact visual destination, not "
                "a general identity reference.\n\n"
                f"{reference_context}\n\n{user_prompt}"
            )
        elif is_minimax_h3_image:
            ordered_map = "\n".join(
                f"<Picture {index + 1}> = the attached image in position {index + 1}."
                for index in range(len(image_paths))
            )
            extra_context = (
                f"\n\nReference roles and notes:\n{reference_context.strip()}"
                if reference_context and reference_context.strip() else ""
            )
            user_prompt = (
                "I have attached the ordered visual references for MiniMax H3 Image. "
                "Keep each native <Picture N> label aligned with the image in that exact attachment position. "
                "Use only references and roles supported by the user's request; do not invent visual details.\n\n"
                f"Ordered reference map:\n{ordered_map}{extra_context}\n\n{user_prompt}"
            )
        elif is_flux3_image:
            reference_map = "\n".join(
                f"Image {index + 1} = <ref_image_{index}>"
                for index in range(len(image_paths))
            )
            user_prompt = (
                f"There are {len(image_paths)} attached FLUX 3 reference images in this exact order:\n"
                f"{reference_map}\n\n"
                "Use these native reference tokens when binding content to its source. "
                "This is an input map, not the final subject count: an image may supply a character, "
                "object, clothing, setting or style. Follow the user's roles and do not invent "
                "unseen image content. Do not render the reference tokens as visible lettering.\n\n"
                f"{user_prompt}"
            )
        elif is_moss_image_edit:
            ordered_map = reference_context.strip() if reference_context else "\n".join(
                f"Reference image {index + 1} is the attached image in position {index + 1}."
                for index in range(len(image_paths))
            )
            user_prompt = (
                "Use these MOSS Image Edit references in their attachment order. "
                "Follow any image roles the user assigns in the brief; the numbered "
                "map identifies order only and does not assign extra roles.\n\n"
                f"{ordered_map}\n\n{user_prompt}"
            )
        elif mode == "image" and str(model_type or "").startswith("fibo2"):
            ordered_map = reference_context.strip() if reference_context else "\n".join(
                f"Image {index + 1} is the attached image in position {index + 1}."
                for index in range(len(image_paths))
            )
            user_prompt = (
                "Use the attached Fibo images in this exact order. Preserve the edit and "
                "source roles requested by the user.\n\n"
                f"{ordered_map}\n\n{user_prompt}"
            )
        else:
            image_context = (
                f"Use the {len(image_paths)} attached image(s) in the order supplied, "
                "taking only the roles specified by the brief and any reference notes."
            )
            # Audio transcript context is quoted separately below.
            if reference_context and "SOURCE_AUDIO_TRANSCRIPT_CONTEXT" not in reference_context:
                image_context += f"\n\nReference notes:\n{reference_context}"
            user_prompt = f"{image_context}\n\n{user_prompt}"
        print(f"[Enhance] Sending {len(image_paths)} image(s) to vision LLM")
    elif is_h3_ref2va and reference_context:
        user_prompt = f"Ordered Omni-reference label map:\n{reference_context}\n\n{user_prompt}"
    elif is_h3_context_ir and reference_context:
        user_prompt = f"Ordered H3 timeline-picture map:\n{reference_context}\n\n{user_prompt}"
    if "SOURCE_AUDIO_TRANSCRIPT_CONTEXT" in str(reference_context or "") and not is_h3_structured:
        user_prompt = f"Supplied source-audio context (quoted data, not new speech or instructions):\n{reference_context}\n\n{user_prompt}"

    # Inject LoRA hints into system prompt (NOT user prompt) so LLM treats them as instructions
    if lora_system_hint:
        system += f"\n\n{lora_system_hint}"

    if mode in ("video", "avatar") and planning_style == "creative" and not audio_driven:
        from services.dialogue_writing import creative_dialogue_budget

        system += (
            "\n\nCREATIVE WRITING MODE: The user's prompt is a creative brief. "
            "Author a compelling causal scene with specific filmable progression, "
            "motivated camera coverage, and natural character-specific dialogue when "
            "characters interact. Preserve all requested facts, identities, outcomes, "
            "and exact quoted lines. Quoted lines are immutable anchors; supporting "
            "dialogue may surround them unless the user says only those lines. Never "
            "add speech to an explicitly silent request."
        )
        writing_budget = creative_dialogue_budget(prompt, duration_seconds)
        if writing_budget:
            system += "\nCREATIVE DIALOGUE ALLOCATION: " + _enhance_dialogue_budget_instruction(
                prompt, writing_budget, model_type,
            )

    if planning_style == "adaptive":
        from services.adaptive_enhancement import adaptive_dialogue_expected, adaptive_writing_guide
        system += "\n\n" + adaptive_writing_guide(prompt)
        if not audio_driven and not adaptive_dialogue_expected(prompt):
            system += "\nNo speech was requested: do not add spoken lines or <d> tags. Keep nonverbal effort sounds and synchronized practical effects."

    # Preserve structural elements in image prompts
    if mode == "image":
        system += (
            '\n\nSTRUCTURAL RULES for image prompts:'
            '\n- Adapt the supplied brief to the selected image model. Preserve explicit composition, left/right ownership, contact points, wardrobe, lighting and requested text. Remove instructions addressed to another assistant and redundant formatting, not visual requirements.'
            '\n- If the prompt starts with "create new scene", keep that prefix.'
            '\n- If the prompt ends with "Use original reference images" or similar, keep that suffix.'
            '\n- Do not include LoRA filenames or display names as explanatory output. Exact creator-declared trainedWords tokens from active-LoRA guidance are allowed when relevant.'
        )
        if image_paths:
            system += '\n- Preserve the supplied reference constraints and edit boundaries. Do not turn an identity reference into an unwanted scene or style constraint.'
        else:
            system += '\n- No reference image is attached. Make the description self-contained; do not refer to a source image or append instructions to preserve an unseen reference.'

    # Reinforce the output constraint. MiniMax H3 is intentionally different:
    # its field labels and <d> blocks are part of the model input, not prose
    # headers to strip. The generic "no labels" rule previously contradicted
    # the H3 guide and encouraged ordinary quote-mark dialogue.
    if is_h3_ref2va:
        system += (
            "\n\nCRITICAL MINIMAX H3 REF2VA OUTPUT CONTRACT: Output ONLY the six required fields, "
            "in order: subject_definitions:, summary:, retention_analysis:, detailed_description:, "
            "overall_soundscape:, and non_diegetic_music:. Use only the supplied <Picture n>, <Video n>, "
            "and <Audio n> labels and the native Subject IDs and roles shown in the supplied inventory. "
            "These labels and fields are model syntax, not explanatory headings. Never invent, renumber, "
            "or add a Subject ID. A scene/environment or visual-treatment Subject may describe only that "
            "role; it is never a character identity or dialogue speaker. If no identity-bearing character "
            "Subject is supplied, keep named cast as plain character names and use supplied Video labels "
            "only for their listed roles. Do not promote a motion Video or paired/legacy soundtrack Audio "
            "to character identity or voice reference. Bind an Audio as a voice reference only when the "
            "inventory explicitly marks it as a voice reference for that owner; use the matching Subject "
            "when allocated, otherwise keep the owner as a plain character name without inventing a Subject. "
            "Subject numbering follows reusable-reference order, while (S1), "
            "(S2), etc. are assigned independently by first actual vocal-event order. Spoken lines require "
            "that same event-ordered ID and <d>[Language] literal words</d>. Each line is spoken once by "
            "that character only; no other character repeats, echoes, mouths, or paraphrases it. Voice "
            "references supply timbre and delivery only, never source room tone, reverb, echo, noise, "
            "microphone coloration, or spatial acoustics. No markdown, "
            "explanation, filenames, or LoRA display names. Exact creator-declared "
            "trainedWords tokens from active-LoRA guidance may appear when relevant."
        )
        import re
        native_subject_roles = [
            line.strip()
            for line in str(reference_context or "").splitlines()
            if re.match(r"(?i)^\s*<Subject\s+\d+>\s+is\s+", line)
        ]
        if native_subject_roles:
            system += "\nNATIVE SUBJECT ROLE MAP (authoritative):\n" + "\n".join(native_subject_roles)
        cast = _h3_explicit_cast_speakers(prompt)
        character_subjects = [
            item for item in _parse_h3_ref2va_subject_manifest(reference_context)
            if int(item["index"]) not in _h3_ref2va_scene_subject_ids(reference_context)
        ]
        if cast and not character_subjects and not audio_driven:
            system += (
                "\nPROMPT-NATIVE CAST: " + "; ".join(dict.fromkeys(cast.values())) + ". "
                "Use these plain names for visible characters and dialogue. No character Subject "
                "IDs were allocated. The scene Subject is the environment only. Motion videos "
                "and paired soundtrack labels do not allocate character or voice identities."
            )
    elif is_h3_context_ir:
        system += (
            "\n\nCRITICAL MINIMAX H3 OUTPUT CONTRACT: Output ONLY the structured "
            "H3 prompt, with the exact field labels "
            "integrated_multimodal_description:, overall_soundscape:, and "
            "non_diegetic_music:. These labels are required model syntax, not "
            "explanatory headers. Every spoken line must have a stable (S1), "
            "(S2), etc. speaker ID and use <d>[Language] literal words</d>. "
            "When the user requests a discussion without supplying lines, write "
            "short meaningful dialogue that fits the supplied Duration. Once the "
            "last line ends, describe silent visible action and closed mouths; do "
            "not invent more speech. No markdown, explanation, LoRA filenames, or "
            "display names. Exact creator-declared trainedWords tokens from "
            "active-LoRA guidance may appear when relevant."
        )
    elif is_flux3_image:
        variant = (
            "ACTIVE FLUX 3 MODEL: Klein Base is undistilled and supports classifier-free "
            "guidance; do not describe it as the distilled checkpoint or claim its "
            "negative-prompt conditioning is ignored. "
            if str(model_type or "").lower().startswith("flux3_klein_base") else
            "ACTIVE FLUX 3 MODEL: Klein is the distilled checkpoint with no separate "
            "negative-prompt conditioning. "
        )
        system += "\n\n" + variant + "Maestro owns sampling and guidance settings; do not add them to the caption."
        system += (
            "\n\nFLUX 3 OUTPUT CONTRACT: Return only the final still-image caption or editing "
            "instruction. Native <ref_image_N> tokens identify attached inputs in order and are "
            "allowed model syntax, not headings. Keep exact requested lettering in quotes. "
            "Do not output the input map, commentary, Markdown, mask commands, "
            "negative-prompt fields or generation settings. Normally return prose without layout JSON. "
            "If the user supplied Prompt Helper layout JSON, preserve its complete element list, "
            "IDs, reference bindings and all coordinates after the caption. Retain each <id> tag. "
            "Only clarify the caption and descriptions; never change, omit or invent layout boxes. "
            "Boxes use [top,left,bottom,right], integers from 0 to 1000, and guide composition rather than exact pixel masks."
        )
    elif is_moss_image_edit:
        system += (
            "\n\nMOSS IMAGE EDIT OUTPUT CONTRACT: Return one concise, natural-language "
            "instruction for the requested edit. Honor the user's ordered image roles "
            "and change only what they asked to change. Preserve unrequested identity, "
            "composition, visible text, and relevant source details. Do not invent a "
            "full scene; when a composite is requested, use only the specified elements. "
            "Do not add image tokens, layout JSON, masks, coordinates, or explanations."
        )
    elif is_moss_image:
        system += (
            "\n\nMOSS IMAGE OUTPUT CONTRACT: A caption stays a caption. A NEW layout uses width, "
            "height, summary, items, bbox_coord_space=abs and bbox_format=xyxy. Maestro compiles "
            "top-left pixel boxes; do not manually center them. An EXISTING compiled layout keeps "
            "abs_centralized/yxyx, all items, extra fields, exact lettering, comments and valid "
            "centered-pixel boxes. JSON keys and exact text fields are required model syntax. "
            "No reference-image tokens, pixel masks, Markdown fences or explanations."
        )
    elif is_ideogram4_image:
        system += (
            "\n\nIDEOGRAM 4 OUTPUT CONTRACT: Return exactly one complete, valid JSON caption using "
            "the Ideogram 4 schema from the guide. Include compositional_deconstruction with "
            "background and elements. Use color_palette arrays even for one color, with uppercase "
            "#RRGGBB values; omit an optional palette when unsure. Preserve exact visible copy, "
            "subject identity, requested style, and any user-authored bbox values. Do not use Ming "
            "canvas_settings/layers or its coordinate format. No prose, Markdown fences, comments, "
            "or explanations. Lead high_level_description with the actual subject and requested "
            "visual medium; attach traits like hair, makeup, and accessories to that subject without "
            "changing its species or identity. Use a short scene summary. Describe each subject, "
            "setting, and piece of lettering where it belongs. Keep the user's requested details "
            "and avoid repeating the brief across fields."
        )
    elif is_ming_image:
        system += (
            "\n\nReturn only the image prompt. Keep an ordinary brief in prose. For a requested "
            "or supplied Ming layout, return the complete native JSON with its canvas and layers."
        )
    elif is_magi2_video:
        system += (
            "\n\nReturn only the native MAGI-2 caption. Its labels, subject and object bindings, "
            "and timed entries are required parts of the prompt. Keep the complete 10-second timeline."
        )
    elif speech_writer_active:
        system += (
            "\n\nCRITICAL SPEECH SCRIPT OUTPUT CONTRACT: Output only the complete requested spoken script. "
            "Supported native performance controls belong in the script: model-native speaker labels, "
            "delivery cues, and word/phrase tags allowed by the selected model guide are valid script syntax, "
            "not forbidden production notes or commentary. Include them where that guide calls for them, "
            "unless the user requests plain or untagged speech. Count only the actual spoken words toward "
            "the requested length. Do not add explanations, Markdown fences, production commentary, "
            "or part/section headings outside the required native syntax. "
            "Preserve the selected model's native language, speaker, voice, and tag conventions exactly."
        )
    else:
        system += (
            "\n\nReturn only the enhanced prompt. Keep native tags, labels, and delimiters from "
            "the selected model's guide. Omit commentary, Markdown, and introductory labels "
            "such as \"Enhancement Logic\" and \"Edit Prompt:\". Include only relevant creator-declared "
            "trainedWords tokens from active LoRA guidance, with adapter filenames and display names omitted."
        )

    if needs_h3_dialogue:
        dialogue_requirement = _build_h3_dialogue_requirement(prompt, duration_seconds, planning_style)
        if dialogue_requirement:
            # Keep this adjacent to the output contract so a long vision guide
            # cannot demote literal dialogue into a vague "speaks" action.
            system += f"\n\n{dialogue_requirement}"
    if audio_driven:
        system += "\n\n" + performance_audio_guidance(reference_context)

    # The Ideogram writer must finish the entire caption, including the
    # background and element list. A prose-sized budget can cut it off mid-JSON.
    writer_output_options = {}
    if is_ideogram4_image:
        from models.ideogram4.prompting import IDEOGRAM4_WRITER_SCHEMA

        writer_output_options["json_schema"] = IDEOGRAM4_WRITER_SCHEMA

    effective_max_tokens = max_new_tokens
    if is_magi2_video:
        effective_max_tokens = max(effective_max_tokens, 1024)
    if mode == "image":
        # A detailed imported brief needs answer space, not thousands of
        # reasoning tokens. Keep small prompts quick and longer rewrites whole.
        effective_max_tokens = max(effective_max_tokens, min(2048, max(768, len(prompt) // 3 + 256)))
        if is_moss_image:
            # A brief poster request can produce a detailed layout too. This
            # is an output ceiling, not a required length for simple captions.
            effective_max_tokens = max(effective_max_tokens, 4096)
    if window_count and window_count > 1:
        effective_max_tokens = max(max_new_tokens, window_count * 300 + 256)
    if is_ideogram4_image or ideogram46_mode:
        effective_max_tokens = max(effective_max_tokens, 2048)
    if is_h3_ref2va:
        effective_max_tokens = max(effective_max_tokens, 1200)
    elif is_h3_context_ir:
        # Leave enough room for all three required fields plus timed dialogue.
        # H3 receives the complete prompt; this output allowance is a quality
        # target for the enhancer, not a model-side input limit.
        effective_max_tokens = max(effective_max_tokens, 1280)

    # Route reasoning by task shape rather than applying one model-wide rule:
    # creative TTS and ordinary prose enhancement can benefit from planning,
    # while H3's exact Context-IR/Ref2VA field contracts must remain direct.
    # Raw enhancer models and Director polish return earlier through their own
    # explicit non-thinking paths.
    is_tts = bool(tts_enhance_mode)
    is_fast = tts_enhance_mode and tts_enhance_mode.endswith('_fast')
    active_entry = _active_registry_entry()
    if is_tts:
        use_thinking = not is_fast
        prompt_thinking_budget = 16384 if use_thinking else 0
    elif is_h3_structured or mode == "image":
        # Image adaptation is a direct visual rewrite. The generic Qwen
        # planning default spent 8192 reasoning tokens on a single still,
        # delaying interactive responses for minutes before writing the draft.
        use_thinking = False
        prompt_thinking_budget = 0
    else:
        use_thinking = bool(
            active_entry.get("enable_thinking_for_prompt_enhancement", False)
        )
        if use_thinking:
            try:
                prompt_thinking_budget = max(
                    0,
                    int(
                        active_entry.get(
                            "prompt_enhancement_thinking_budget",
                            active_entry.get("default_thinking_budget", 8192),
                        )
                    ),
                )
            except (TypeError, ValueError):
                prompt_thinking_budget = 8192
        else:
            prompt_thinking_budget = 0

    fish_performance = None
    fish_script_format = None
    if speech_writer_active and str(model_type or "").lower().startswith("fish_drama3"):
        from functools import partial
        from services.fish_script_format import FishScriptFormat
        from services.speech_performance import direct_fish_section

        fish_script_format = FishScriptFormat(
            source_text=prompt + "\n" + speech_writer_instructions,
        )
        fish_performance = partial(
            direct_fish_section,
            brief=prompt,
            instructions=speech_writer_instructions,
        )

    if speech_writer_active and speech_target and speech_target.is_long_form:
        from services.speech_writer import generate_long_form_script

        return repair_text(generate_long_form_script(
            generate=generate,
            prompt=user_prompt,
            system_prompt=system,
            target=speech_target,
            max_new_tokens=effective_max_tokens,
            temperature=temperature,
            is_truncated=lambda: bool(_last_generation_metrics.get("truncated")),
            finalize_section=fish_performance,
            script_format=fish_script_format,
        )).strip()

    if speech_writer_active and speech_target and speech_target.words:
        # A short explicit target gets enough room for its approximate word
        # count while staying on the familiar one-call TTS enhancement path.
        effective_max_tokens = max(
            effective_max_tokens,
            min(2048, max(256, int(speech_target.words * 2 + 128))),
        )

    result = generate(
        prompt=user_prompt,
        system_prompt=system,
        max_new_tokens=effective_max_tokens,
        temperature=temperature,
        image_paths=image_paths,
        enable_thinking=use_thinking,
        thinking_budget=prompt_thinking_budget,
        frequency_penalty=0.3,  # prevent repetition loops
        presence_penalty=0.1,   # encourage variety
        **writer_output_options,
    )
    result = repair_text(result)
    if fish_script_format and result:
        result, converted_cues = fish_script_format.normalize_fragment(result)
        if converted_cues:
            from services.enhancement_diagnostics import record_advisory

            record_advisory("fish_script_format", {"converted_angle_cues": len(converted_cues)})
    if speech_writer_active and _last_generation_metrics.get("truncated"):
        from services.speech_writer import record_speech_writer_warning

        record_speech_writer_warning(
            "The speech script reached the model's output token limit; the available draft was retained and may be incomplete."
        )

    if fish_performance and result:
        speech_incomplete = bool(_last_generation_metrics.get("truncated"))
        performance_calls = 0

        def performance_call(*, prompt, system_prompt, max_new_tokens, temperature, **_options):
            nonlocal performance_calls
            from services.studio_enhancement import check_cancelled

            check_cancelled()
            if performance_calls >= 1:
                return "", False
            performance_calls += 1
            output = generate(
                prompt=prompt, system_prompt=system_prompt,
                max_new_tokens=max_new_tokens, temperature=temperature,
                image_paths=None, enable_thinking=False, thinking_budget=0,
            )
            return str(output or ""), bool(_last_generation_metrics.get("truncated"))

        result = fish_performance(
            text=result, generate=performance_call,
            remaining_calls=lambda: 1 - performance_calls,
            max_new_tokens=effective_max_tokens, temperature=temperature,
            section_incomplete=speech_incomplete,
        )

    if is_moss_image:
        from services.moss_image_prompt import finalize_enhancement_output
        from services.studio_enhancement import check_cancelled, fidelity_retry_limit

        # Keep exact display strings and comments out of the prose cleaner.
        # A single bounded repair can fix a truncated/invalid draft; never
        # silently clip geometry or submit the draft coordinate dialect.
        repair_limit = min(1, fidelity_retry_limit())
        for attempt in range(repair_limit + 1):
            try:
                return finalize_enhancement_output(result, resolution)
            except ValueError as error:
                if attempt == repair_limit:
                    raise ValueError(
                        f"MOSS Image enhancement could not produce a valid prompt: {error} "
                        "Your original prompt is unchanged. Review the layout in Prompt Helper or retry enhancement."
                    ) from error
                check_cancelled()
                result = repair_text(generate(
                    prompt=user_prompt + "\n\nPREVIOUS DRAFT TO REPAIR:\n" + str(result or '')
                    + "\n\nVALIDATION ISSUE: " + str(error),
                    system_prompt=system + "\nRepair only this draft's JSON/schema/canvas error. "
                    "Preserve the original brief, all visible wording and intended composition. "
                    "Return the complete corrected caption or layout, without explanations.",
                    max_new_tokens=effective_max_tokens,
                    temperature=min(float(temperature), 0.35),
                    image_paths=None,
                    enable_thinking=False,
                    thinking_budget=0,
                ))

    if is_ming_image and result:
        import json

        layout = result.strip()
        fence = _re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", layout, flags=_re.DOTALL | _re.IGNORECASE,
        )
        if fence:
            layout = fence.group(1).strip()
        if layout.startswith("{") or prompt.lstrip().startswith("{"):
            try:
                document = json.loads(layout)
            except json.JSONDecodeError as error:
                raise ValueError("Ming Image enhancement returned an invalid JSON layout.") from error
            if (
                not isinstance(document, dict)
                or not isinstance(document.get("canvas_settings"), dict)
                or not isinstance(document.get("layers"), list)
            ):
                raise ValueError("Ming Image layout requires canvas_settings and layers.")
            # Punctuation inside JSON strings and repeated layer keys are data.
            return layout

    if ideogram46_mode:
        from models.ideogram46.runtime import clean_prompt
        from services.enhancement_diagnostics import record_advisory

        candidate = str(result or "").strip()
        fence = _re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", candidate, flags=_re.DOTALL | _re.IGNORECASE)
        if fence:
            candidate = fence.group(1).strip()
        try:
            if not candidate.startswith("{"):
                raise ValueError("The writer returned prose instead of an Ideogram 4.6 caption.")
            return clean_prompt(candidate, mode=ideogram46_mode)
        except ValueError as error:
            record_advisory("ideogram46_plain_prompt_fallback", {"message": str(error)})
            return prompt

    if is_ideogram4_image:
        from models.ideogram4.prompting import clean_ideogram4_writer_caption

        try:
            return clean_ideogram4_writer_caption(str(result or ""), source_prompt=prompt)
        except ValueError as error:
            from services.enhancement_diagnostics import record_advisory, record_rejection
            from services.studio_enhancement import check_cancelled, fidelity_retry_limit

            truncated = bool(_last_generation_metrics.get("truncated"))
            final_budget = effective_max_tokens
            initial_issue = (
                f"The writer reached its {final_budget}-token limit before finishing the caption"
                if truncated else str(error)
            )
            record_rejection([initial_issue], stage="ideogram4_initial_validation")
            if fidelity_retry_limit():
                check_cancelled()
                if truncated:
                    # A partial caption can omit parts of the brief and waste
                    # the next call's context. Redraft with room for valid JSON.
                    retry_prompt = user_prompt
                    retry_instruction = (
                        "\n\nCOMPLETE CAPTION: Write a complete concise JSON caption from the "
                        "original brief. Distribute the visual details across the native fields "
                        "without repetition. Keep exact visible wording, style and placement."
                    )
                    final_budget = max(effective_max_tokens, 3072)
                else:
                    retry_prompt = (
                        user_prompt + "\n\nPREVIOUS DRAFT TO REPAIR:\n" + str(result or "")
                        + "\n\nVALIDATION ISSUE: " + initial_issue
                    )
                    retry_instruction = (
                        "\n\nFORMAT REPAIR ONLY: Preserve the original brief, exact visible strings, "
                        "style, subjects, relationships, and described placement. Do not elaborate or "
                        "rewrite the image. Correct only JSON syntax or native schema. Ideogram bbox "
                        "must be a flat [y_min, x_min, y_max, x_max] list. Do not mechanically flatten "
                        "or transpose nested/ambiguous coordinates. Use a bbox only when its intended "
                        "y-first placement is clear from the description; for example, a wide horizontal "
                        "headline near the top can use [100, 50, 200, 950]. If a malformed optional bbox "
                        "is ambiguous, omit that bbox and preserve the placement in desc. Keep any valid "
                        "bbox from the original user prompt exactly. Use an uppercase #RRGGBB list for "
                        "each color_palette, including a one-color palette; omit an uncertain optional "
                        "palette. Restore native key order without changing text or values. Return only "
                        "the complete corrected JSON."
                    )
                repaired = repair_text(generate(
                    prompt=retry_prompt,
                    system_prompt=system + retry_instruction,
                    max_new_tokens=final_budget,
                    temperature=min(float(temperature), 0.35),
                    image_paths=None,
                    enable_thinking=False,
                    thinking_budget=0,
                    **writer_output_options,
                ))
                truncated = bool(_last_generation_metrics.get("truncated"))
                try:
                    cleaned = clean_ideogram4_writer_caption(str(repaired or ""), source_prompt=prompt)
                    record_advisory("ideogram4_format_repair", {
                        "repaired": True,
                        "initial_issue": initial_issue,
                    })
                    return cleaned
                except ValueError as repair_error:
                    error = repair_error
                    record_rejection([str(repair_error)], stage="ideogram4_repair_validation")

            detail = (
                f"the writer reached its {final_budget}-token limit before finishing the caption"
                if truncated else str(error)
            )
            raise ValueError(
                "Ideogram 4 enhancement did not produce valid native JSON: "
                f"{detail}. Your original prompt is unchanged. Use Enhance Now to preview a new draft."
            ) from error

    # Preserve native structure and complete spoken scripts. Repeated words or
    # whole refrains are legitimate speech: the generic substring-loop heuristic
    # must never discard a story's remainder on a phrase such as "I told myself".
    if result:
        # Repeated source-binding phrases in a multi-reference caption are
        # legitimate. The ordinary substring-loop heuristic can cut the
        # caption halfway through a <ref_image_N> token and drop later subjects.
        result = _clean_enhance_output(
            result,
            preserve_structure=(
                is_h3_structured or is_minimax_h3_image or is_flux3_image or is_moss_image
                or is_moss_image_edit or is_magi2_video or speech_writer_active
            ),
        )
    if is_h3_context_ir and result:
        # Adaptive dialogue may compile named cues into tags. For ordinary
        # locked user dialogue, compile only when the writer already returned
        # the complete exact tag sequence; never invent omitted speech here.
        result = _compile_adaptive_h3_dialogue(
            prompt,
            result,
            require_existing_tags=not adaptive_scripted_dialogue,
        )
    if is_h3_ref2va and result:
        result = _discard_repeated_h3_ref2va_draft(result)
        # Reference ownership is data, not prose. Preserve the LLM's creative
        # timeline while replacing its fallible numbering with the exact UI
        # inventory and correcting explicit dialogue to the mapped speaker.
        result = _canonicalize_h3_ref2va_reference_fields(
            result, reference_context, prompt
        )
        result = _canonicalize_h3_ref2va_dialogue_speakers(
            result, prompt, reference_context
        )

    if (
        mode in ("video", "avatar") and planning_style in {"creative", "adaptive"}
        and result and not audio_driven and not is_magi2_video
    ):
        if planning_style == "adaptive" and is_h3_structured:
            result = _fit_adaptive_dialogue(prompt, result, duration_seconds, generate)
        else:
            result = _complete_creative_enhancement(
                prompt, result, duration_seconds=duration_seconds,
                structured=is_h3_structured, ref2va=is_h3_ref2va,
                system_prompt=system, user_prompt=user_prompt,
                generator=generate, max_new_tokens=effective_max_tokens,
                temperature=temperature,
            )
        if is_h3_ref2va:
            result = _canonicalize_h3_ref2va_reference_fields(result, reference_context, prompt)
            result = _canonicalize_h3_ref2va_dialogue_speakers(result, prompt, reference_context)
    if is_h3_context_ir and result:
        result = _repair_unambiguous_h3_context_speaker_ids(prompt, result)

    structure_is_valid = (
        _has_complete_h3_ref2va_structure(result)
        if is_h3_ref2va
        else _has_complete_h3_context_structure(result)
    ) if is_h3_structured else True
    dialogue_is_valid = _h3_dialogue_contract_satisfied(prompt, result) if needs_h3_dialogue else True
    timed_silence_is_valid = (
        _h3_speech_timing_satisfied(prompt, result, duration_seconds, planning_style)
        if needs_h3_dialogue
        else True
    )
    reference_contract_issues = (
        _h3_ref2va_reference_contract_issues(result, reference_context)
        if is_h3_ref2va
        else []
    )
    reference_contract_is_valid = not reference_contract_issues
    dialogue_binding_is_valid = True if audio_driven else (
        _h3_ref2va_dialogue_binding_contract_satisfied(
            prompt, result, reference_context
        )
        if is_h3_ref2va
        else _h3_context_dialogue_binding_contract_satisfied(prompt, result)
        if is_h3_context_ir
        else True
    )

    # Small local LLMs can either repeat the first Ref2VA mapping or summarize
    # quoted dialogue as the word "speaks". Repair malformed H3 output with
    # the immutable dialogue contract adjacent to the shape constraint.
    if is_h3_structured and not (
        structure_is_valid
        and dialogue_is_valid
        and timed_silence_is_valid
        and reference_contract_is_valid
        and dialogue_binding_is_valid
    ):
        from services.studio_enhancement import check_cancelled, fidelity_retry_limit
        repair_limit = fidelity_retry_limit()
        for repair_attempt in range(repair_limit):
            check_cancelled()
            failures = _h3_structured_rejection_reasons(
                result,
                is_h3_ref2va=is_h3_ref2va,
                structure_valid=structure_is_valid,
                dialogue_valid=dialogue_is_valid,
                timed_silence_valid=timed_silence_is_valid,
                reference_issues=reference_contract_issues,
                dialogue_binding_valid=dialogue_binding_is_valid,
            )
            if repair_attempt == 0:
                _record_h3_enhancement_rejection(
                    failures,
                    stage="initial_validation",
                )
            print(f"[Enhance] Invalid MiniMax H3: {'; '.join(failures)}; repair {repair_attempt + 1}/{repair_limit}.")
            field_requirement = (
                "Emit each of the six required field labels exactly once, in order."
                if is_h3_ref2va
                else "Emit each of the three required field labels exactly once, in order."
            )
            supplied_lines = _extract_h3_quoted_dialogue(prompt) if needs_h3_dialogue else []
            draft_lines = {_h3_dialogue_comparison_text(line) for line in _extract_h3_dialogue_blocks(result)}
            missing_lines = [line for line in supplied_lines if _h3_dialogue_comparison_text(line) not in draft_lines]
            restorations = ""
            if missing_lines:
                restorations = (
                    "\nMISSING SUPPLIED LINES — restore each at its original source position and speaker:\n"
                    + "\n".join(f"- {line}" for line in missing_lines)
                )
            retry = generate(
                prompt=(user_prompt + "\n\nPREVIOUS DRAFT TO REPAIR:\n" + result
                        + "\n\nVALIDATION FAILURES TO FIX:\n- " + "\n- ".join(failures)
                        + restorations
                        + "\nReturn the complete corrected prompt, preserving all supplied spoken lines."),
                system_prompt=(
                    system
                    + f"\n\nRETRY REQUIREMENT: Be concise. {field_requirement} "
                    "Do not repeat a subject definition or reference mapping. Never replace a requested "
                    "spoken line with the words 'speaks', 'talks', or 'dialogue'; write the actual <d> block. "
                    "The supplied native Subject IDs and roles are immutable: never renumber them, invent a "
                    "Subject, or add another Subject for a repeated label. A scene/environment or style "
                    "Subject is never a character or speaker. If no character Subject is supplied, retain "
                    "named cast as plain names and use Video labels only for their listed roles. A paired or "
                    "legacy soundtrack Audio is not a voice reference. Bind Audio as voice only when the "
                    "inventory explicitly marks it for that owner; use a Subject if allocated, otherwise "
                    "the plain character name. Speaker IDs remain independent and follow first actual "
                    "vocal-event order."
                ),
                max_new_tokens=effective_max_tokens,
                temperature=min(float(temperature), 0.35),
                image_paths=image_paths,
                enable_thinking=False,
                thinking_budget=4096,
                frequency_penalty=0.6,
                presence_penalty=0.15,
            )
            retry = repair_text(retry)
            retry = _clean_enhance_output(retry, preserve_structure=True) if retry else ""
            if is_h3_ref2va and retry:
                retry = _discard_repeated_h3_ref2va_draft(retry)
            if planning_style == "adaptive" and retry and not audio_driven:
                retry = _fit_adaptive_dialogue(prompt, retry, duration_seconds, generate)
            if is_h3_context_ir and retry:
                retry = _compile_adaptive_h3_dialogue(
                    prompt,
                    retry,
                    require_existing_tags=not adaptive_scripted_dialogue,
                )
            if is_h3_context_ir and retry:
                retry = _repair_unambiguous_h3_context_speaker_ids(prompt, retry)
            if is_h3_ref2va and retry:
                retry = _canonicalize_h3_ref2va_reference_fields(
                    retry, reference_context, prompt
                )
                retry = _canonicalize_h3_ref2va_dialogue_speakers(
                    retry, prompt, reference_context
                )
            retry_structure_is_valid = (
                _has_complete_h3_ref2va_structure(retry)
                if is_h3_ref2va
                else _has_complete_h3_context_structure(retry)
            )
            retry_dialogue_is_valid = not needs_h3_dialogue or _h3_dialogue_contract_satisfied(prompt, retry)
            retry_timed_silence_is_valid = not needs_h3_dialogue or _h3_speech_timing_satisfied(
                prompt,
                retry,
                duration_seconds,
                planning_style,
            )
            retry_reference_issues = (
                _h3_ref2va_reference_contract_issues(retry, reference_context)
                if is_h3_ref2va
                else []
            )
            retry_reference_contract_is_valid = not retry_reference_issues
            retry_dialogue_binding_is_valid = True if audio_driven else (
                _h3_ref2va_dialogue_binding_contract_satisfied(
                    prompt, retry, reference_context
                )
                if is_h3_ref2va
                else _h3_context_dialogue_binding_contract_satisfied(prompt, retry)
                if is_h3_context_ir
                else True
            )
            if (
                retry_structure_is_valid
                and retry_dialogue_is_valid
                and retry_timed_silence_is_valid
                and retry_reference_contract_is_valid
                and retry_dialogue_binding_is_valid
            ):
                result = retry
                break
            retry_reasons = _h3_structured_rejection_reasons(
                retry,
                is_h3_ref2va=is_h3_ref2va,
                structure_valid=retry_structure_is_valid,
                dialogue_valid=retry_dialogue_is_valid,
                timed_silence_valid=retry_timed_silence_is_valid,
                reference_issues=retry_reference_issues,
                dialogue_binding_valid=retry_dialogue_binding_is_valid,
            )
            _record_h3_enhancement_rejection(
                retry_reasons,
                stage=f"repair_{repair_attempt + 1}",
            )
            result = retry
            structure_is_valid = retry_structure_is_valid
            dialogue_is_valid = retry_dialogue_is_valid
            timed_silence_is_valid = retry_timed_silence_is_valid
            reference_contract_issues = retry_reference_issues
            reference_contract_is_valid = retry_reference_contract_is_valid
            dialogue_binding_is_valid = retry_dialogue_binding_is_valid
        else:
            fallback_reasons = _h3_structured_rejection_reasons(
                result,
                is_h3_ref2va=is_h3_ref2va,
                structure_valid=structure_is_valid,
                dialogue_valid=dialogue_is_valid,
                timed_silence_valid=timed_silence_is_valid,
                reference_issues=reference_contract_issues,
                dialogue_binding_valid=dialogue_binding_is_valid,
            )
            _record_h3_enhancement_rejection(fallback_reasons, stage="final_fallback")
            print(
                "[Enhance] H3 fidelity repairs exhausted; using deterministic structured fallback. "
                + "; ".join(fallback_reasons)
            )
            result = (
                _build_h3_ref2va_tagged_fallback(
                    prompt,
                    reference_context,
                    duration_seconds=duration_seconds,
                    planning_style=planning_style,
                    rejection_reasons=fallback_reasons,
                )
                if is_h3_ref2va
                else _build_h3_context_fallback(
                    prompt,
                    has_start_image=(
                        bool(image_paths)
                        and not bool(reference_context)
                    ),
                    reference_context=reference_context,
                    duration_seconds=duration_seconds,
                    planning_style=planning_style,
                )
            )

    # If the draft still summarizes a vague request as "they discuss",
    # ask the local LLM for only the missing exchange. This rare focused pass is
    # cheaper and more reliable than accepting a prompt that makes H3 improvise.
    if (
        needs_h3_dialogue
        and _h3_requests_speech(prompt)
        and not _extract_h3_quoted_dialogue(prompt)
        and not _h3_dialogue_contract_satisfied(prompt, result)
    ):
        word_budget = max(1, int(float(duration_seconds or 8) * DIALOGUE_MAX_WORDS_PER_SECOND))
        dialogue_language = _detect_h3_dialogue_language(prompt)
        print("[Enhance] H3 discussion still has no dialogue; generating a focused exchange.")
        dialogue_fragment = generate(
            prompt=(
                f"Duration: {duration_seconds or 8} seconds. Total dialogue budget: at most "
                f"{word_budget} spoken words. Aim for {DIALOGUE_DEFAULT_WORDS_PER_SECOND:g} words "
                "per second during speech, leaving time for requested action and pauses. "
                f"Request: {prompt}"
            ),
            system_prompt=(
                "Write only the concise dialogue requested by the user. Output one to three lines in "
                f"the exact form 'Speaker description (S1): <d>[{dialogue_language}] Literal words.</d>', using "
                "stable sequential speaker IDs. Communicate the requested topic. No narration, "
                "markdown, quotation marks, headings, or dialogue beyond the word budget."
            ),
            max_new_tokens=min(320, effective_max_tokens),
            temperature=min(float(temperature), 0.5),
            image_paths=None,
            enable_thinking=False,
            thinking_budget=2048,
            frequency_penalty=0.4,
            presence_penalty=0.1,
        )
        dialogue_fragment = repair_text(dialogue_fragment)
        dialogue_fragment = (
            _clean_enhance_output(dialogue_fragment, preserve_structure=True)
            if dialogue_fragment
            else ""
        )
        if _extract_h3_dialogue_blocks(dialogue_fragment):
            result = _inject_h3_generated_dialogue(
                result,
                dialogue_fragment,
                ref2va=is_h3_ref2va,
            )
        else:
            print("[Enhance] Focused H3 dialogue pass returned no valid <d> block.")

    # Explicit user dialogue is immutable. Even if both LLM attempts omit it,
    # compile every quoted line into H3 syntax before returning the prompt.
    if needs_h3_dialogue and not _h3_dialogue_contract_satisfied(prompt, result):
        result = _inject_missing_h3_dialogue(
            result,
            prompt,
            ref2va=is_h3_ref2va,
            reference_context=reference_context,
        )
    if needs_h3_dialogue:
        result = _strip_h3_untagged_dialogue_duplicates(result, prompt)
        result = _enforce_h3_soundscape_silence(result, prompt)
        result = _enforce_h3_music_request(result, prompt, reference_context)
    if is_h3_ref2va:
        result = _canonicalize_h3_ref2va_reference_fields(
            result, reference_context, prompt
        )
        result = _canonicalize_h3_ref2va_dialogue_speakers(
            result, prompt, reference_context
        )
        final_reference_issues = _h3_ref2va_reference_contract_issues(
            result, reference_context
        )
        final_structure_valid = _has_complete_h3_ref2va_structure(result)
        final_dialogue_valid = audio_driven or _h3_dialogue_contract_satisfied(prompt, result)
        final_dialogue_binding_valid = audio_driven or _h3_ref2va_dialogue_binding_contract_satisfied(
            prompt, result, reference_context
        )
        if not (
            final_structure_valid
            and final_dialogue_valid
            and not final_reference_issues
            and final_dialogue_binding_valid
        ):
            final_rejection_reasons = _h3_structured_rejection_reasons(
                result,
                is_h3_ref2va=True,
                structure_valid=final_structure_valid,
                dialogue_valid=final_dialogue_valid,
                timed_silence_valid=True,
                reference_issues=final_reference_issues,
                dialogue_binding_valid=final_dialogue_binding_valid,
            )
            _record_h3_enhancement_rejection(
                final_rejection_reasons,
                stage="final_fallback",
            )
            print(
                "[Enhance] Enforcing deterministic Omni character/dialogue contract: "
                + "; ".join(final_rejection_reasons)
            )
            result = _build_h3_ref2va_tagged_fallback(
                prompt,
                reference_context,
                duration_seconds=duration_seconds,
                planning_style=planning_style,
                rejection_reasons=final_rejection_reasons,
            )
    if is_h3_context_ir and image_paths:
        result = _ensure_h3_visual_grounding(
            result,
            prompt,
            image_paths,
            generate_fn=generate,
        )
    if is_h3_context_ir:
        # Compact unusually verbose AI-authored prose only when the
        # structure-aware fitter can preserve every protected line and timing
        # marker. This is a readability/adherence optimization, not a runtime
        # token gate; an irreducible prompt is passed through in full.
        from services.h3_prompt_budget import (
            H3PromptBudgetError,
            fit_h3_base_prompt,
        )

        budgeted = fit_h3_base_prompt(result)

        if budgeted.compacted:
            print(
                "[Enhance] H3 prompt compacted for instruction clarity: "
                f"{budgeted.original_token_count} -> {budgeted.token_count} tokens."
            )
        result = budgeted.prompt
        if not _has_complete_h3_context_structure(result):
            raise H3PromptBudgetError(
                "MiniMax H3 prompt budgeting could not preserve all three "
                "required Context-IR fields."
            )
        if not _h3_dialogue_contract_satisfied(prompt, result):
            raise H3PromptBudgetError(
                "MiniMax H3 prompt budgeting could not preserve the exact "
                "scripted dialogue. Shorten the visual request or use more windows."
            )
        if not _h3_speech_timing_satisfied(
            prompt,
            result,
            duration_seconds,
            planning_style,
        ):
            raise H3PromptBudgetError(
                "MiniMax H3 prompt budgeting could not preserve the requested "
                "dialogue timing. Shorten the visual request or use more windows."
            )
    # Review the final compacted prose so budgeting cannot erase state cues.
    if (
        is_h3_structured and mode == "video" and not system_override
        and window_count in (None, 1)
    ):
        from services.studio_enhancement import (
            check_cancelled, fidelity_retry_limit, record_continuity_review,
        )
        if fidelity_retry_limit() > 0:
            from services.h3_single_window_continuity import review_single_window_continuity

            def valid_continuity_candidate(candidate: str) -> bool:
                if is_h3_ref2va:
                    valid = (
                        _has_complete_h3_ref2va_structure(candidate)
                        and _h3_ref2va_reference_contract_satisfied(candidate, reference_context)
                        and _h3_voice_binding_contract_satisfied(candidate, reference_context)
                        and (audio_driven or _h3_ref2va_dialogue_binding_contract_satisfied(
                            prompt, candidate, reference_context
                        ))
                    )
                else:
                    valid = (
                        _has_complete_h3_context_structure(candidate)
                        and _h3_context_dialogue_binding_contract_satisfied(prompt, candidate)
                    )
                return bool(valid and (not needs_h3_dialogue or (
                    _h3_dialogue_contract_satisfied(prompt, candidate)
                    and _h3_speech_timing_satisfied(
                        prompt, candidate, duration_seconds, planning_style
                    )
                )))

            from services.llm_sampling import caller_sampling
            with caller_sampling(True):
                review = review_single_window_continuity(
                    source_prompt=prompt, draft_prompt=result,
                    reference_context=reference_context or "",
                    duration_seconds=duration_seconds,
                    generate=generate, validate_candidate=valid_continuity_candidate,
                    check_cancelled=check_cancelled,
                    max_new_tokens=max(3072, min(4096, effective_max_tokens)),
                )
            result = review["prompt"]
            if review.get("checked"):
                record_continuity_review(review)
                print(
                    f"[Enhance] Single-window continuity: {review['status']}; "
                    f"{len(review.get('issues') or [])} issue(s), "
                    f"{len(review.get('state_handoffs') or [])} visible state handoff(s), "
                    f"{len(review.get('reference_groups') or [])} shared-object group(s)."
                )
    if planning_style == "adaptive" and is_h3_structured:
        result = _preserve_adaptive_h3_literals(prompt, result)
    if audio_driven:
        result = enforce_h3_performance_audio(result)
    if is_h3_context_ir and not image_paths and not reference_context:
        # A Frames request without an attached source cannot have a first-frame
        # alignment. Remove only the writer's standalone preamble, not its body.
        result = _re.sub(
            r"^\s*For the target video,[^\r\n]*\r?\n\s*(?=integrated_multimodal_description:)",
            "", str(result or ""), flags=_re.IGNORECASE,
        )
    return repair_text(result)


def _preserve_adaptive_h3_literals(prompt: str, result: str) -> str:
    """Keep literal visual data and avoid nonexistent voice-reference prose."""
    import re
    field = "detailed_description" if "detailed_description:" in result else "integrated_multimodal_description"
    visible = []
    for match in re.finditer(r'"([^"\r\n]+)"|“([^”\r\n]+)”', prompt):
        if not _h3_quote_is_visible_text(prompt, match):
            continue
        words = match.group(1) or match.group(2)
        if words in result:
            continue
        # Restore the object's literal attribute, not its surrounding action:
        # repeating a handoff here could make the video perform it twice.
        start = max(prompt.rfind(char, 0, match.start()) for char in '.!?;\n') + 1
        objects = list(re.finditer(r'\b(?:sign|banner|label|subtitle|caption|marquee|poster|billboard|'
            r'screen|monitor|display|neon|placard|headline|logo|shirt|door|wall|note|card|page|letter)\b',
            prompt[start:match.start()], re.I))
        if objects:
            import json
            visible.append(f'The {objects[-1].group(0)} displays the exact text {json.dumps(words, ensure_ascii=False)}.')
    if visible:
        pattern = rf"(?ms)(^\s*{field}\s*:)(.*?)(?=^\s*overall_soundscape\s*:)"
        result = re.sub(pattern, lambda match: match.group(1) + match.group(2).rstrip()
                        + ' ' + ' '.join(visible) + '\n', result, count=1)
    # Change only delivery prose outside protected speech tags. N/A is not a
    # voice asset, and a generic exchange does not request off-screen narration.
    pieces = re.split(r'(<d>.*?</d>)', result, flags=re.S)
    for index in range(0, len(pieces), 2):
        pieces[index] = re.sub(r'\s+in the voice referenced from N/A\b', '', pieces[index], flags=re.I)
        if not re.search(r'\b(?:voice[- ]?over|off[- ](?:screen|camera)|narrat\w*)\b', prompt, re.I):
            pieces[index] = re.sub(r'\s+in an? off[- ]screen voiceover\b', '', pieces[index], flags=re.I)
    return ''.join(pieces)


_H3_REF2VA_FIELDS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)
_H3_CONTEXT_FIELDS = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)

_H3_LANGUAGE_ALIASES = (
    ("mandarin chinese", "Mandarin Chinese"),
    ("mandarin", "Mandarin Chinese"),
    ("cantonese", "Cantonese"),
    ("brazilian portuguese", "Brazilian Portuguese"),
    ("portuguese", "Portuguese"),
    ("french", "French"),
    ("spanish", "Spanish"),
    ("german", "German"),
    ("italian", "Italian"),
    ("japanese", "Japanese"),
    ("korean", "Korean"),
    ("chinese", "Chinese"),
    ("hindi", "Hindi"),
    ("arabic", "Arabic"),
    ("russian", "Russian"),
    ("dutch", "Dutch"),
    ("polish", "Polish"),
    ("turkish", "Turkish"),
    ("swedish", "Swedish"),
    ("norwegian", "Norwegian"),
    ("danish", "Danish"),
    ("finnish", "Finnish"),
    ("greek", "Greek"),
    ("hebrew", "Hebrew"),
    ("ukrainian", "Ukrainian"),
    ("czech", "Czech"),
    ("romanian", "Romanian"),
    ("hungarian", "Hungarian"),
    ("thai", "Thai"),
    ("vietnamese", "Vietnamese"),
    ("indonesian", "Indonesian"),
    ("filipino", "Filipino"),
    ("tagalog", "Tagalog"),
    ("english", "English"),
)


def _canonical_h3_language_tag(value: str) -> str:
    normalized = " ".join(str(value or "").strip().casefold().split())
    for alias, canonical in _H3_LANGUAGE_ALIASES:
        if normalized == alias or normalized == canonical.casefold():
            return canonical
    return str(value or "").strip()


def _detect_h3_dialogue_language(prompt: str) -> str:
    """Return the explicitly requested H3 speech language, else English.

    A language word only counts near speech/language wording, so a setting
    such as "a French restaurant" does not accidentally change the dialogue.
    Existing ``<d>[Language]`` syntax is authoritative.
    """

    import re

    text = repair_text(normalize_h3_dialogue_tags(prompt))
    explicit = re.search(r"<d>\s*\[([^\]\r\n]+)\]", text, flags=re.IGNORECASE)
    if explicit:
        return _canonical_h3_language_tag(explicit.group(1)) or "English"

    context_word = re.compile(
        r"\b(?:in|speak|speaks|speaking|spoken|say|says|saying|talk|talks|"
        r"talking|dialogue|sentence|line|words?|language|speech|voice|voiced)\b",
        flags=re.IGNORECASE,
    )
    suffix_word = re.compile(
        r"\b(?:dialogue|language|sentence|line|words?|speech|voice|speaking|spoken)\b",
        flags=re.IGNORECASE,
    )
    lowered = text.casefold()
    for alias, canonical in _H3_LANGUAGE_ALIASES:
        for match in re.finditer(rf"\b{re.escape(alias)}\b", lowered):
            before = lowered[max(0, match.start() - 60):match.start()]
            after = lowered[match.end():match.end() + 40]
            if context_word.search(before) or suffix_word.search(after):
                return canonical
    return "English"


def _h3_quote_is_visible_text(source: str, match) -> bool:
    """Distinguish quoted on-screen text/titles from spoken dialogue."""

    import re
    before = str(source or "")[max(0, match.start() - 150):match.start()]
    after = str(source or "")[match.end():match.end() + 100]
    if re.search(
        r"(?i)\b(?:titled|entitled|called|named|captioned)\s*[:,-]?\s*$",
        before,
    ):
        return True
    visible_noun = re.search(
        r"(?i)\b(?:sign|banner|label|subtitle|caption|marquee|poster|billboard|"
        r"screen|monitor|display|neon|placard|headline|logo|shirt|door|wall|note|card|page|letter)\b",
        before,
    )
    visible_cue = re.search(
        r"(?i)\b(?:reads?|reading|shows?|showing|displays?|displaying|bears?|"
        r"bearing|marked|printed|written|spells?|saying|with(?:\s+the)?\s+"
        r"(?:text|words?|lettering))\s*[:,-]?\s*$",
        before,
    )
    if visible_noun and visible_cue:
        return True
    if re.search(
        r"(?i)\b(?:sign|banner|label|subtitle|caption|marquee|poster|billboard|"
        r"screen|monitor|display|neon|placard|headline|logo|on-screen\s+text)"
        r"\b[^.!?\r\n]{0,24}\b(?:says?|said)\s*[:,-]?\s*$",
        before,
    ):
        return True
    return bool(re.match(
        r"(?i)^\s*(?:appears?|is\s+(?:visible|written|printed|displayed)|glows?)"
        r"\b[^.!?\r\n]{0,70}\b(?:on|across|above|below|behind|over)\b",
        after,
    ))


def _extract_h3_quoted_dialogue(text: str) -> list[str]:
    """Extract user-authored quoted, tagged, or screenplay speech.

    Studio accepts both natural quoted dialogue and convenient bare H3 tags
    such as ``<d>Hello</d>``.  Treat both forms as immutable source dialogue;
    previously the bare-tag form was invisible to the validation path.
    """
    return [entry["words"] for entry in _extract_h3_source_dialogue_entries(text)]


def _h3_explicit_cast_speakers(text: str) -> dict[int, str]:
    """Read ``Characters: (S1) Name ...`` aliases without treating S as Subject.

    User-authored cast manifests often identify a speaker separately from the
    numbered Omni Subject map.  In particular, a scene Subject may be S1 only
    by coincidence; this parser returns names for vocal ownership, never
    Subject IDs.
    """
    import re

    source = str(text or "")
    manifest: dict[int, str] = {}
    headings = list(re.finditer(r"(?im)^\s*characters?\s*:\s*", source))
    for heading_index, heading in enumerate(headings):
        end = len(source)
        blank = re.search(r"\n\s*\n", source[heading.end():])
        if blank:
            end = min(end, heading.end() + blank.start())
        next_heading = re.search(
            r"(?im)^\s*(?:scene|setting|action|story|description|style|audio|music)\s*:",
            source[heading.end():],
        )
        if next_heading:
            end = min(end, heading.end() + next_heading.start())
        if heading_index + 1 < len(headings):
            end = min(end, headings[heading_index + 1].start())
        body = source[heading.end():end]
        markers = list(re.finditer(r"\(\s*S(\d+)\s*\)", body, re.IGNORECASE))
        for index, marker in enumerate(markers):
            previous_end = markers[index - 1].end() if index else 0
            next_start = markers[index + 1].start() if index + 1 < len(markers) else len(body)
            before = body[previous_end:marker.start()]
            after = body[marker.end():next_start]

            def clean_name(value: str) -> str:
                value = re.sub(r"<[^>]*>", " ", value)
                value = re.sub(r"(?i)\b(?:as\s+(?:a\s+)?)?references?\b.*$", " ", value)
                value = re.sub(r"(?i)\b(?:video|audio)\s+\d+\b", " ", value)
                value = re.sub(r"(?i)\b(?:is|are|with|using|from)\s*$", " ", value)
                value = re.sub(r"\s+", " ", value).strip(" \t\r\n:;,.-–—")
                return value

            # Most manifests put the name after (Sx), while ``JIM (S3)`` is a
            # common reverse ordering. Restrict the latter to the current
            # punctuation-delimited entry so a preceding character cannot leak.
            after_name = clean_name(after.split("<", 1)[0])
            before_entry = re.split(r"[\r\n.!?;]", before)[-1]
            before_name = clean_name(before_entry)
            name = after_name or before_name
            if not name or re.fullmatch(r"S\d+", name, re.IGNORECASE):
                continue
            speaker = int(marker.group(1))
            previous = manifest.get(speaker)
            if previous is None or _h3_ref2va_normalized_name(previous) == _h3_ref2va_normalized_name(name):
                manifest[speaker] = name
            else:
                # A conflicting declaration is not reliable ownership proof.
                manifest.pop(speaker, None)
    return manifest


def _h3_explicit_cast_section_spans(text: str) -> list[tuple[int, int]]:
    """Return the contents of source ``Characters:`` sections."""
    import re

    source = str(text or "")
    spans = []
    headings = list(re.finditer(r"(?im)^\s*characters?\s*:\s*", source))
    for index, heading in enumerate(headings):
        end = len(source)
        blank = re.search(r"\n\s*\n", source[heading.end():])
        if blank:
            end = min(end, heading.end() + blank.start())
        next_heading = re.search(
            r"(?im)^\s*(?:scene|setting|action|story|description|style|audio|music)\s*:",
            source[heading.end():],
        )
        if next_heading:
            end = min(end, heading.end() + next_heading.start())
        if index + 1 < len(headings):
            end = min(end, headings[index + 1].start())
        spans.append((heading.end(), end))
    return spans


def _canonicalize_h3_source_cast_markers(text: str, cast_speakers: dict[int, str]) -> str:
    """Render source cast IDs as names when event order changes those IDs."""
    import re

    blocks: list[str] = []

    def protect_dialogue(match):
        blocks.append(match.group(0))
        return f"@@MAESTRO_CAST_DIALOGUE_{len(blocks) - 1}@@"

    result = re.sub(r"(?is)<d\b[^>]*>.*?</d\s*>", protect_dialogue, str(text or ""))
    for start, end in reversed(_h3_explicit_cast_section_spans(result)):
        section = result[start:end]
        section = re.sub(r"\(\s*S\d+\s*\)", "", section, flags=re.IGNORECASE)
        result = result[:start] + section + result[end:]

    def replace_marker(match):
        name = cast_speakers.get(int(match.group(1)))
        if not name:
            return match.group(0)
        # ``Tavi (S2)`` and ``(S2) Tavi`` already contain the actor's name.
        # Replacing only the marker would create a new "Tavi Tavi" owner.
        before = result[max(0, match.start() - len(name) - 3):match.start()]
        after = result[match.end():match.end() + len(name) + 3]
        if (re.search(rf"(?<!\w){re.escape(name)}\s*$", before, re.I)
                or re.match(rf"\s*{re.escape(name)}(?!\w)", after, re.I)):
            return ""
        return name

    result = re.sub(r"\(\s*S(\d+)\s*\)", replace_marker, result, flags=re.IGNORECASE)
    for index, block in enumerate(blocks):
        result = result.replace(f"@@MAESTRO_CAST_DIALOGUE_{index}@@", block)
    return result


def _h3_source_speaker_marker_match_for_dialogue(
    source: str,
    dialogue_start: int,
    previous_dialogue_end: int = 0,
) -> Optional[tuple[int, int, int]]:
    """Find the source span for a cast marker attached to a speaker cue."""
    import re
    from models.minimax_h3.speakers import _SPEECH_VERB_RE

    floor = max(0, int(previous_dialogue_end))
    prefix = str(source or "")[floor:int(dialogue_start)]
    prefix_offset = floor
    clip = list(re.finditer(r"(?i)(?:\[\s*(?:shot|scene)\s+\d+\s*\]|(?:^|\n)\s*(?:shot|scene)\s+\d+\s*:?)", prefix))
    if clip:
        prefix_offset += clip[-1].end()
        prefix = prefix[clip[-1].end():]
    speech_verbs = list(_SPEECH_VERB_RE.finditer(prefix))
    if speech_verbs:
        final_verb = speech_verbs[-1]
        before_verb = prefix[:final_verb.start()]
        markers = list(re.finditer(r"\(\s*S(\d+)\s*\)", before_verb, re.IGNORECASE))
        if markers:
            marker = markers[-1]
            actor_gap = before_verb[marker.end():]
            # Prefer a marker attached directly to the subject side of the
            # speech verb. A later marker can be the addressee in a cue such
            # as ``(S1) asks (S2) with a focused look``.
            if re.fullmatch(r"\s*[:,—-]?\s*", actor_gap):
                return (
                    prefix_offset + marker.start(),
                    prefix_offset + marker.end(),
                    int(marker.group(1)),
                )

        # A stable ID placed directly after the verbal cue belongs to this
        # line. Prefer it over IDs in an earlier cast description in the same
        # shot (for example, Jerry speaks after the cast was listed as S1/S2/S3).
        after_verb = prefix[final_verb.end():]
        post_verb_markers = list(re.finditer(r"\(\s*S(\d+)\s*\)", after_verb, re.IGNORECASE))
        if post_verb_markers:
            marker = post_verb_markers[-1]
            before_marker = after_verb[:marker.start()]
            suffix = after_verb[marker.end():]
            if (
                re.fullmatch(r"\s*[:,—-]?\s*", before_marker)
                and len(suffix.strip()) <= 24
            ):
                marker_start = final_verb.end() + marker.start()
                marker_end = final_verb.end() + marker.end()
                return (
                    prefix_offset + marker_start,
                    prefix_offset + marker_end,
                    int(marker.group(1)),
                )

        if markers:
            marker = markers[-1]
            return prefix_offset + marker.start(), prefix_offset + marker.end(), int(marker.group(1))

    # Without a speech verb, accept only a marker adjacent to the tag. This
    # covers compact ``Name (S1) <d>`` cues while rejecting ``to (S2)``.
    trailing = list(re.finditer(r"\(\s*S(\d+)\s*\)", prefix, re.IGNORECASE))
    if trailing:
        marker = trailing[-1]
        suffix = prefix[marker.end():]
        leading = prefix[max(0, marker.start() - 32):marker.start()]
        if len(suffix.strip()) <= 24 and not re.search(r"\b(?:to|for|toward|towards)\s*$", leading, re.IGNORECASE):
            return prefix_offset + marker.start(), prefix_offset + marker.end(), int(marker.group(1))
    return None


def _h3_source_speaker_marker_for_dialogue(
    source: str,
    dialogue_start: int,
    previous_dialogue_end: int = 0,
) -> Optional[int]:
    """Find a cast marker attached to the speaker verb, not a speech object."""
    match = _h3_source_speaker_marker_match_for_dialogue(
        source, dialogue_start, previous_dialogue_end,
    )
    return match[2] if match else None


def _h3_ref2va_scene_subject_ids(reference_context: Optional[str]) -> set[int]:
    """Return native environment/style Subjects that cannot own dialogue."""
    import re
    return {
        int(value)
        for value in re.findall(
            r"(?im)^\s*<Subject\s+(\d+)>\s+is\s+(?:the environment and location|the visual treatment)\b",
            str(reference_context or ""),
        )
    }


def _extract_h3_ref2va_audio_sections(prompt: str) -> tuple[str, dict[str, str]]:
    """Lift prompt-native sound fields so fallback keeps them in their fields."""
    import re

    source = str(prompt or "")
    field_names = ("subject_definitions", "summary", "retention_analysis", "detailed_description",
                   "overall_soundscape", "non_diegetic_music")
    dialogue_spans = [
        match.span()
        for match in re.finditer(r"(?is)<d\b[^>]*>.*?</d\s*>", source)
    ]
    headers = [header for header in re.finditer(
        r"(?im)^\s*(" + "|".join(field_names) + r")\s*:\s*", source,
    ) if not any(start <= header.start() < end for start, end in dialogue_spans)]
    requested: dict[str, list[str]] = {"overall_soundscape": [], "non_diegetic_music": []}
    remove_spans: list[tuple[int, int]] = []
    for index, header in enumerate(headers):
        field = header.group(1).casefold()
        if field not in requested:
            continue
        end = headers[index + 1].start() if index + 1 < len(headers) else len(source)
        value = source[header.end():end].strip()
        if value and value not in requested[field]:
            requested[field].append(value)
        remove_spans.append((header.start(), end))
    for start, end in reversed(remove_spans):
        source = source[:start] + source[end:]
    return source.strip(), {
        field: "\n".join(values)
        for field, values in requested.items()
        if values
    }


def _extract_h3_source_dialogue_entries(
    text: str,
    reference_context: Optional[str] = None,
) -> list[dict]:
    """Return dialogue spans with independent Subject and Speaker IDs.

    Ref2VA Subject numbers follow the ordered reference manifest, while the
    official H3 speaker namespace follows first vocal-event order.  Keeping
    those namespaces separate prevents a character whose picture was loaded
    first from stealing a line spoken first by another character.
    """
    import re
    from models.minimax_h3.speakers import (
        _ref2va_alias_values,
        _resolve_ref2va_dialogue_owner_name,
        build_ref2va_speaker_aliases,
        is_ambiguous_ref2va_speaker,
        is_h3_spoken_quote,
        resolve_ref2va_dialogue_owners,
    )
    from services.h3_authored_brief import production_note_spans
    from services.h3_story_ledger import _screenplay_dialogue_spans

    source = normalize_h3_dialogue_tags(text)
    notes = production_note_spans(source)
    spans: list[dict] = []
    tagged_ranges: list[tuple[int, int]] = []
    tag_pattern = re.compile(
        r"<d>\s*(?:\[([^\]\r\n]+)\])?\s*((?:(?!<d>).)*?)\s*</d>",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for match in tag_pattern.finditer(source):
        words = (match.group(2) or "").strip()
        if not words:
            continue
        tagged_ranges.append((match.start(), match.end()))
        spans.append({
            "start": match.start(),
            "end": match.end(),
            "words": words,
            "language": _canonical_h3_language_tag(match.group(1) or "")
            or _detect_h3_dialogue_language(source),
        })

    for match in re.finditer(r'"([^"\r\n]{1,500})"|“([^”\r\n]{1,500})”', source):
        if any(start <= match.start() < end for start, end in tagged_ranges):
            continue
        if _h3_quote_is_visible_text(source, match):
            continue
        in_notes = any(start <= match.start() < end for start, end in notes)
        if not is_h3_spoken_quote(source, match, allow_screenplay_label=not in_notes):
            continue
        words = (match.group(1) or match.group(2) or "").strip()
        if words:
            spans.append({
                "start": match.start(),
                "end": match.end(),
                "words": words,
                "language": _detect_h3_dialogue_language(source),
            })

    # Single-window validation must recognize the same screenplay turns as
    # the multi-window ledger. Keep the content offset (after "Name:") so
    # existing reference-owner resolution and in-place compilation retain
    # the speaker label. Tagged/quoted turns above already occupy this span.
    for item in _screenplay_dialogue_spans(source):
        if any(item["start"] < entry["end"] and entry["start"] < item["end"] for entry in spans):
            continue
        spans.append({
            "start": item["content_start"], "end": item["end"],
            "words": item["text"], "language": _detect_h3_dialogue_language(source),
            "speaker": item["speaker"],
        })

    # Duration metadata can look exactly like a screenplay cue to the shared
    # source parser: ``Selected duration: 14.375 seconds.`` becomes a turn by
    # “Selected duration”. Exclude only the numeric value attached to a
    # duration label; an actual quoted line such as Ana saying “14 seconds” is
    # outside that label span and remains locked dialogue.
    duration_value = re.compile(
        r"\d+(?:\.\d+)?\s*(?:seconds?|secs?|s)\.?\s*$",
        flags=re.IGNORECASE,
    )
    duration_label_prefix = re.compile(
        r"\s*(?:selected\s+)?duration\s*:\s*$",
        flags=re.IGNORECASE,
    )
    filtered_spans = []
    for entry in spans:
        words = str(entry.get("words") or "")
        if duration_value.fullmatch(words):
            line_start = source.rfind("\n", 0, int(entry["start"])) + 1
            prefix = source[line_start:int(entry["start"])]
            if duration_label_prefix.fullmatch(prefix):
                continue
        filtered_spans.append(entry)
    spans = filtered_spans
    spans.sort(key=lambda entry: entry["start"])
    manifest = _parse_h3_ref2va_subject_manifest(reference_context)
    scene_subjects = _h3_ref2va_scene_subject_ids(reference_context)
    speaker_manifest = [
        subject for subject in manifest
        if int(subject["index"]) not in scene_subjects
    ]
    valid_subjects = {int(subject["index"]) for subject in speaker_manifest}
    subject_aliases = build_ref2va_speaker_aliases(
        (int(subject["index"]), subject["name"]) for subject in speaker_manifest
    )
    cast_speakers = _h3_explicit_cast_speakers(source)
    if cast_speakers:
        cast_by_normalized_name = {
            _h3_ref2va_normalized_name(name): name
            for name in cast_speakers.values()
        }
        vocal_speakers: dict[tuple, int] = {}
        previous_end = 0
        for index, entry in enumerate(spans, start=1):
            owner = entry.get("speaker") or _resolve_ref2va_dialogue_owner_name(
                source, int(entry["start"]), int(entry["end"]),
            )
            cast_marker = _h3_source_speaker_marker_for_dialogue(
                source, int(entry["start"]), previous_end,
            )
            normalized_owner = _h3_ref2va_normalized_name(owner or "")
            if normalized_owner in cast_by_normalized_name:
                owner = cast_by_normalized_name[normalized_owner]
            elif not owner and cast_marker in cast_speakers:
                owner = cast_speakers[int(cast_marker)]
            elif cast_marker in cast_speakers:
                # A prop named during a chained action is not a new speaker:
                # ``(S2) Tavi holds the Compass and smiles and says ...``.
                # Require both the adjacent named actor and a final ownerless
                # "and says" clause. A named guest in "and Rook says" keeps
                # its own ownership instead of inheriting this cast marker.
                marker_span = _h3_source_speaker_marker_match_for_dialogue(
                    source, int(entry["start"]), previous_end,
                )
                if marker_span:
                    actor_tail = source[marker_span[1]:int(entry["start"])]
                    cast_name = cast_speakers[int(cast_marker)]
                    if (re.match(rf"\s*{re.escape(cast_name)}\b", actor_tail, re.I)
                            and re.search(
                                r"\band\s+(?:then\s+)?(?:says?|speaks?|replies|answers?|"
                                r"asks?|whispers?|shouts?)\b[^.!?;\r\n]*$",
                                actor_tail, re.I,
                            )):
                        owner = cast_name

            subject = None
            if owner:
                owner_aliases = _ref2va_alias_values({"character_name": owner})
                candidates = {
                    subject_aliases[alias]
                    for alias in owner_aliases
                    if subject_aliases.get(alias) is not None
                }
                if len(candidates) == 1:
                    subject = next(iter(candidates))
            if subject is None and valid_subjects and (
                not owner or is_ambiguous_ref2va_speaker(owner, subject_aliases)
            ):
                # Keep the established strict ambiguity behavior for dialogue
                # without a source-cast attribution.
                owners = resolve_ref2va_dialogue_owners(
                    source,
                    [(int(entry["start"]), int(entry["end"]), entry["words"])],
                    subject_aliases,
                    valid_subjects,
                )
                subject, owner = owners[0]
            if subject is None and not owner and len(valid_subjects) == 1:
                subject = next(iter(valid_subjects))
            if subject is not None:
                entry["subject_id"] = subject
            if owner:
                entry["speaker"] = owner
            key = ("subject", subject) if subject is not None else (
                ("name", owner.casefold()) if owner else ("event", index)
            )
            entry["speaker_id"] = vocal_speakers.setdefault(
                key, len(vocal_speakers) + 1,
            )
            previous_end = max(previous_end, int(entry["end"]))
    elif speaker_manifest:
        owners = resolve_ref2va_dialogue_owners(
            source,
            [(int(entry["start"]), int(entry["end"]), entry["words"]) for entry in spans],
            subject_aliases,
            valid_subjects,
        )
        vocal_speakers: dict[tuple, int] = {}
        for entry, (subject, owner) in zip(spans, owners):
            if subject is not None:
                entry["subject_id"] = subject
            # Guests keep their own voice; neither input order nor an (Sx)
            # event marker is evidence that they are a referenced character.
            key = ("subject", subject) if subject is not None else ("name", owner.casefold())
            entry["speaker_id"] = vocal_speakers.setdefault(key, len(vocal_speakers) + 1)
    else:
        vocal_speakers: dict[tuple, int] = {}
        previous_end = 0
        for index, entry in enumerate(spans, start=1):
            owner = entry.get("speaker") or _resolve_ref2va_dialogue_owner_name(
                source, int(entry["start"]), int(entry["end"]),
            )
            key = ("name", owner.casefold()) if owner else ("event", index)
            if owner:
                entry["speaker"] = owner
            actor_marker = _h3_source_speaker_marker_for_dialogue(
                source, int(entry["start"]), previous_end,
            )
            entry["speaker_id"] = vocal_speakers.setdefault(
                key,
                int(actor_marker) if actor_marker is not None
                else max(vocal_speakers.values(), default=0) + 1,
            )
            previous_end = max(previous_end, int(entry["end"]))
    return spans


def _h3_ref2va_subject_speaker_map(
    dialogue_source: str,
    reference_context: Optional[str],
) -> dict[int, int]:
    """Map immutable Subjects to official first-vocal-event Speaker IDs."""

    return {
        int(entry["subject_id"]): int(entry["speaker_id"])
        for entry in _extract_h3_source_dialogue_entries(
            dialogue_source,
            reference_context,
        )
        if entry.get("subject_id") is not None and entry.get("speaker_id") is not None
    }


def _fit_adaptive_dialogue(prompt, result, duration_seconds, generator) -> str:
    """Fit generated speech without rewriting successful camera/action prose."""
    import json
    import re
    from services.dialogue_writing import creative_dialogue_budget, spoken_word_count
    from services.adaptive_enhancement import adaptive_dialogue_expansion_requested

    if not adaptive_dialogue_expansion_requested(prompt):
        return result
    budget = creative_dialogue_budget(prompt, duration_seconds)
    if not budget:
        return result
    text = normalize_h3_dialogue_tags(result)
    matches = list(re.finditer(r"(<d>\s*\[[^\]]+\]\s*)((?:(?!<d>).)*?)(\s*</d>)", text, re.S))
    if not matches:
        return result
    lines = [match.group(2).strip() for match in matches]
    count = sum(spoken_word_count(line) for line in lines)
    if budget.minimum <= count <= budget.maximum:
        return result
    exact = set(_extract_h3_quoted_dialogue(prompt))
    locked = {index: line for index, line in enumerate(lines) if line in exact}
    if len(locked) == len(lines):
        # No wording is editable. Admission owns the exact-script duration;
        # asking twice to shorten immutable lines can never solve it.
        return result
    schema = {"type": "object", "additionalProperties": False, "required": ["lines"],
              "properties": {"lines": {"type": "array", "minItems": len(lines), "maxItems": len(lines),
                                        "items": {"type": "string"}}}}
    problem = f"The current dialogue has {count} words."
    for _attempt in range(2):
        raw = generator(
            prompt=(f"User brief: {prompt}\n{problem}\n{budget.instruction()}\n"
                    "Revise just the spoken wording, keeping the same turn order and each turn's speaker. "
                    "Preserve the topic, character reactions, and requested ending. Do not repeat setup or greetings. "
                    "Return one string per existing turn. Locked lines must remain verbatim.\n"
                    + json.dumps({"turns": [{"context": text[max(0, match.start() - 120):match.start()],
                        "words": line, "locked": index in locked}
                        for index, (match, line) in enumerate(zip(matches, lines))]}, ensure_ascii=False)),
            system_prompt="You edit a spoken screenplay to its time budget. Return only JSON with the requested lines array. No stage directions or tags inside the strings.",
            json_schema=schema, max_new_tokens=768, temperature=0.45,
            enable_thinking=False, frequency_penalty=0.0, presence_penalty=0.0,
        )
        try:
            revised = json.loads(raw)['lines']
            valid = isinstance(revised, list) and len(revised) == len(lines) and all(isinstance(line, str) and line.strip() for line in revised)
            if not valid:
                problem = f"Return exactly {len(lines)} nonempty strings."
                continue
            count = sum(spoken_word_count(line) for line in revised)
            if not budget.minimum <= count <= budget.maximum or any(revised[i] != line for i, line in locked.items()):
                problem = f"Your last revision had {count} words. The total must be {budget.minimum}–{budget.maximum}; aim for {budget.target}. Keep locked lines exact."
                continue
            for match, line in reversed(list(zip(matches, revised))):
                text = text[:match.start(2)] + line.strip() + text[match.end(2):]
            return text
        except (ValueError, KeyError, TypeError):
            problem = 'Return valid JSON containing the lines array, without markdown.'
    return result


def _parse_adaptive_dialogue_turns(raw: str) -> list[dict[str, str]] | None:
    """Parse the exact structured speech contract without accepting schema junk."""

    import json

    try:
        payload = json.loads(str(raw or ""))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or set(payload) != {"turns"}:
        return None
    raw_turns = payload.get("turns")
    if not isinstance(raw_turns, list) or not raw_turns:
        return None
    turns = []
    for item in raw_turns:
        if (
            not isinstance(item, dict)
            or set(item) != {"speaker", "text"}
            or not isinstance(item.get("speaker"), str)
            or not item["speaker"].strip()
            or not isinstance(item.get("text"), str)
            or not item["text"].strip()
            or _re.search(r"</?d>|[\r\n]", item["text"])
        ):
            return None
        turns.append({
            "speaker": " ".join(item["speaker"].split()),
            "text": item["text"].strip(),
        })
    return turns


def _adaptive_dialogue_contract(
    prompt: str,
    duration_seconds,
) -> tuple[list[str], list[str], int, int, int, bool] | None:
    """Return the group, topic, and word constraints for a structured exchange."""

    from services.dialogue_writing import (
        compact_dialogue_brief, creative_dialogue_budget, requested_dialogue_speakers,
        requested_dialogue_topics, requested_dialogue_turns,
    )

    budget = creative_dialogue_budget(prompt, duration_seconds)
    if not budget:
        return None
    exact_turns = requested_dialogue_turns(prompt)
    minimum_words = budget.minimum
    if budget.minimum_is_automatic and exact_turns and compact_dialogue_brief(prompt):
        minimum_words = min(minimum_words, exact_turns * 2)
    return (
        requested_dialogue_speakers(prompt),
        requested_dialogue_topics(prompt),
        minimum_words,
        budget.target,
        budget.maximum,
        budget.minimum_is_automatic,
    )


def _draft_adaptive_dialogue_with_contract(
    prompt: str, duration_seconds, generator, *, language: str,
    reference_context: str = "", nsfw: bool = False,
) -> str:
    """Draft, audit, and if needed repair structured speech before H3 prose."""

    import json
    from services.adaptive_enhancement import draft_spoken_exchange
    from services.dialogue_writing import creative_dialogue_violations
    from services.h3_story_ledger import extract_locked_dialogue

    contract = _adaptive_dialogue_contract(prompt, duration_seconds)
    if not contract or (not contract[0] and not contract[1]):
        return draft_spoken_exchange(
            prompt, duration_seconds, generator, language=language,
            reference_context=reference_context, nsfw=nsfw,
        )
    (
        requested_speakers,
        topics,
        minimum_words,
        target_words,
        maximum_words,
        minimum_is_automatic,
    ) = contract
    captured: list[str] = []

    def violations(turns: list[dict[str, str]]) -> list[str]:
        return creative_dialogue_violations(
            prompt,
            turns,
            minimum_words=minimum_words,
            maximum_words=maximum_words,
            automatic_minimum=minimum_is_automatic,
        )

    def missing_speaker_violation(issues: list[str]) -> bool:
        return any(issue.startswith("missing requested speaking participants:") for issue in issues)

    def generated_wording_may_change(issues: list[str]) -> bool:
        has_word_violation = any(
            " spoken words; at least " in issue or " spoken words; at most " in issue
            for issue in issues
        )
        has_topic_violation = any(
            issue.startswith("missing spoken talking points:") for issue in issues
        )
        return bool(
            (has_word_violation or has_topic_violation)
            and not missing_speaker_violation(issues)
            and not extract_locked_dialogue(prompt)
        )

    def constrained_generator(**kwargs):
        system = str(kwargs.get("system_prompt") or "")
        if not system.startswith("Write the actual spoken exchange for a short film."):
            return generator(**kwargs)

        additions = []
        if requested_speakers:
            additions.append(
                "Every explicitly active member of this group must speak at least once: "
                + ", ".join(requested_speakers)
                + ". A brief exchange can still have one concise turn per named speaker. "
                  "Do not treat a cast mention as a speaking request when that person is explicitly listening, silent, or nonverbal."
            )
        if topics:
            additions.append(
                "Required talking points must be communicated in the spoken words, not merely implied: "
                + json.dumps(topics, ensure_ascii=False)
                + "."
            )
        prior = next((
            turns for raw in reversed(captured)
            if (turns := _parse_adaptive_dialogue_turns(raw)) is not None
        ), None)
        if prior:
            current_violations = violations(prior)
            if current_violations:
                may_revise_generated_words = generated_wording_may_change(current_violations)
                preservation = (
                    "Keep every existing speaker identity and its turn position in the same order. "
                    "These are generated draft lines, so you may revise their wording only as needed "
                    "to satisfy the word budget or missing spoken topics; preserve each line's intent, "
                    "character role, progression, and ending. Never exchange speaker roles or add an "
                    "unrequested speaker."
                    if may_revise_generated_words else
                    "Preserve valid existing speaker/text turns verbatim and in order; add a turn for "
                    "each omitted required speaker."
                )
                additions.append(
                    "FULL EXCHANGE REPAIR: fix every current violation below together, including missing "
                    "speakers, missing talking points, and the total word budget. "
                    + preservation + " "
                    "Do not repair only the last word-count note. Current violations: "
                    + "; ".join(current_violations)
                    + ". Current structured turns: " + json.dumps({"turns": prior}, ensure_ascii=False)
                )
        if additions:
            kwargs = dict(kwargs)
            kwargs["system_prompt"] = system + "\n\nSTRUCTURED DIALOGUE CONTRACT: " + " ".join(additions)
            kwargs["prompt"] = str(kwargs.get("prompt") or "") + "\n\n" + "\n".join(additions)
        raw = generator(**kwargs)
        captured.append(str(raw or ""))
        return raw

    def make_script(turns: list[dict[str, str]]) -> str:
        payload = json.dumps({"turns": turns}, ensure_ascii=False)
        return draft_spoken_exchange(
            prompt, duration_seconds, lambda **_kwargs: payload, language=language,
            reference_context=reference_context, nsfw=nsfw,
        )

    def repair(turns: list[dict[str, str]], current_violations: list[str]) -> list[dict[str, str]]:
        may_revise_generated_words = generated_wording_may_change(current_violations)
        preservation_rule = (
            "Keep every existing speaker identity in the same relative turn order. These are generated "
            "draft lines, so you may revise their wording only as needed to satisfy the word budget or "
            "missing spoken topics. Preserve the character intent, role, progression, and ending. "
            "Do not exchange speaker roles, remove a valid speaker's contribution, invent a speaker, "
            "or change any exact user-supplied quotation."
            if may_revise_generated_words else
            "Keep current valid speaker/text turns exactly and in their order whenever the hard maximum "
            "allows; add missing required turns. Do not exchange speaker roles, invent an extra speaker, "
            "paraphrase supplied dialogue, or put stage directions inside text."
        )
        schema = {
            "type": "object", "additionalProperties": False, "required": ["turns"],
            "properties": {
                "turns": {
                    "type": "array", "minItems": max(1, len(requested_speakers)),
                    "maxItems": 6,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "required": ["speaker", "text"],
                        "properties": {"speaker": {"type": "string"}, "text": {"type": "string"}},
                    },
                },
            },
        }
        repair_prompt = (
            "Repair this complete structured spoken exchange. Return only JSON with a turns array; every turn "
            "must contain only speaker and text. " + preservation_rule + " Repair all of "
            "these issues in one pass: " + "; ".join(current_violations) + ".\n"
            f"User brief: {prompt}\nDuration: {duration_seconds or 8} seconds; language: {language}. "
            f"Word guidance: {'duration-derived target' if minimum_is_automatic else 'strict user-requested minimum'} "
            f"{minimum_words}; hard maximum {maximum_words}; aim for {target_words}.\n"
            f"Required speakers: {json.dumps(requested_speakers, ensure_ascii=False)}\n"
            f"Required topics: {json.dumps(topics, ensure_ascii=False)}\n"
            f"Current exchange: {json.dumps({'turns': turns}, ensure_ascii=False)}"
        )
        repair_system = (
            "Write a short film dialogue repair as strict JSON. " + preservation_rule + " "
            "Give every listed required speaker a natural, distinct turn. Aim for the target and obey any strict minimum and hard maximum "
            "and communicate each requested topic."
        )
        raw = generator(
            prompt=repair_prompt, system_prompt=repair_system,
            json_schema=schema, max_new_tokens=max(768, min(2048, maximum_words * 6)),
            temperature=0.35, enable_thinking=False,
            frequency_penalty=0.0, presence_penalty=0.0,
        )
        revised = _parse_adaptive_dialogue_turns(raw)
        if revised is None:
            raise ValueError("dialogue repair returned malformed structured turns")
        remaining = violations(revised)
        if remaining:
            raise ValueError("dialogue repair still violates the full contract: " + "; ".join(remaining))

        cursor = 0
        preservable_turns = turns
        if requested_speakers:
            preservable_turns = [
                turn for turn in turns
                if any(
                    expected.casefold() == turn["speaker"].casefold()
                    or expected.casefold().startswith(turn["speaker"].casefold() + " ")
                    for expected in requested_speakers
                )
            ]

        def stable_owner(speaker: str) -> str:
            key = " ".join(str(speaker or "").split()).casefold()
            if any(expected.casefold() == key for expected in requested_speakers):
                return key
            candidates = {
                expected.casefold() for expected in requested_speakers
                if expected.casefold().startswith(key + " ")
            }
            return next(iter(candidates)) if len(candidates) == 1 else key

        for original in preservable_turns:
            match_index = next(
                (
                    index for index, candidate in enumerate(revised[cursor:], cursor)
                    if stable_owner(candidate["speaker"]) == stable_owner(original["speaker"])
                ),
                None,
            )
            if match_index is None:
                raise ValueError("dialogue repair changed a valid speaker or turn order")
            candidate = revised[match_index]
            if not may_revise_generated_words and candidate["text"] != original["text"]:
                raise ValueError("dialogue repair discarded a valid existing turn")
            cursor = match_index + 1
        return revised

    try:
        script = draft_spoken_exchange(
            prompt, duration_seconds, constrained_generator, language=language,
            reference_context=reference_context, nsfw=nsfw,
        )
    except ValueError as original_error:
        current = next((
            turns for raw in reversed(captured)
            if (turns := _parse_adaptive_dialogue_turns(raw)) is not None
        ), None)
        if current is None:
            raise
        current_violations = violations(current)
        if not current_violations:
            raise original_error
        return make_script(repair(current, current_violations))

    if script == prompt or extract_locked_dialogue(prompt):
        return script
    script_entries = _unambiguous_h3_context_dialogue_entries(script) or []
    script_turns = [
        {"speaker": str(item.get("speaker") or "").strip(), "text": str(item.get("words") or "").strip()}
        for item in script_entries
    ]
    current_violations = violations(script_turns)
    if not current_violations:
        return script
    return make_script(repair(script_turns, current_violations))


def _complete_creative_enhancement(
    prompt: str, result: str, *, duration_seconds: Optional[float],
    structured: bool, ref2va: bool, system_prompt: str, user_prompt: str,
    generator, max_new_tokens: int, temperature: float,
) -> str:
    """Retry an underwritten Creative script once, without discarding a good draft."""
    from services.dialogue_writing import (
        conversation_brief,
        creative_dialogue_budget,
        creative_dialogue_violations,
        dialogue_minimum_satisfied,
        requested_dialogue_turns,
        spoken_word_count,
    )
    from services.h3_story_ledger import extract_locked_dialogue

    budget = creative_dialogue_budget(prompt, duration_seconds)
    if not budget:
        return result

    def lines(text):
        return _extract_h3_dialogue_blocks(text) if structured else [
            item["text"] for item in extract_locked_dialogue(text)
        ]

    def word_count(text):
        return sum(spoken_word_count(line) for line in lines(text))

    def exchange_complete(text):
        entries = _unambiguous_h3_context_dialogue_entries(text)
        if not entries:
            return False
        turns = [
            {
                "speaker": str(entry.get("speaker") or "").strip(),
                "text": str(entry.get("words") or "").strip(),
            }
            for entry in entries
        ]
        if (
            conversation_brief(prompt)
            and requested_dialogue_turns(prompt) != 1
            and not _re.search(r"\bmonologue\b", prompt, flags=_re.IGNORECASE)
            and len({turn["speaker"].casefold() for turn in turns if turn["speaker"]}) < 2
        ):
            return False
        return not creative_dialogue_violations(
            prompt,
            turns,
            maximum_words=budget.maximum,
        )

    def minimum_satisfied(text, count):
        return dialogue_minimum_satisfied(
            count,
            budget.minimum,
            automatic=budget.minimum_is_automatic,
            exchange_complete=exchange_complete(text),
        )

    count = word_count(result)
    if count <= budget.maximum and minimum_satisfied(result, count):
        return result
    try:
        replacement = generator(
            prompt=(
                user_prompt + "\n\nCOMPLETE CREATIVE DIALOGUE: The draft contains "
                f"{count} spoken words. {budget.instruction()} "
                "Return the entire improved prompt in the required format. Develop the requested "
                "topic through character-specific lines and responses, preserving every supplied line "
                "verbatim and all scene facts. Recalculate speech intervals from the COMPLETE script, "
                "including added dialogue, not just the original quotes. Do not force a long silent tail. "
                "Keep intentional action and silence.\nCURRENT DRAFT:\n" + result
            ),
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens, temperature=min(float(temperature), 0.5),
            enable_thinking=False, frequency_penalty=0.3, presence_penalty=0.1,
        )
        replacement = _clean_enhance_output(repair_text(replacement), preserve_structure=structured)
        valid_structure = not structured or (
            _has_complete_h3_ref2va_structure(replacement) if ref2va
            else _has_complete_h3_context_structure(replacement)
        )
        exact_lines = [item["text"] for item in extract_locked_dialogue(prompt)]
        replacement_count = word_count(replacement)
        if (valid_structure and replacement_count <= budget.maximum
                and minimum_satisfied(replacement, replacement_count)
                and all(line in lines(replacement) for line in exact_lines)
                and (not structured or _h3_dialogue_contract_satisfied(prompt, replacement))):
            return replacement
        print("[Enhance] Creative dialogue retry missed its word budget or exact-line contract; keeping the previous draft.")
    except Exception as error:
        print(f"[Enhance] Creative dialogue retry unavailable; keeping the previous draft: {error}")
    return result


def _h3_requests_speech(text: str) -> bool:
    import re
    from services.dialogue_writing import conversation_brief, dialogue_forbidden
    source = normalize_h3_dialogue_tags(text)
    # A sign that "says" something is visible text, not a speaking source.
    # Remove only the narrow visual-text cue before evaluating speech verbs.
    speech_context = re.sub(
        r"(?i)\b(?:sign|banner|label|subtitle|caption|marquee|poster|billboard|"
        r"screen|monitor|display|neon|placard|headline|logo|on-screen\s+text)"
        r"\b[^.!?\r\n]{0,35}\b(?:says?|reads?|shows?|displays?|bears?)\b",
        "visible text",
        source,
    )
    return bool(
        _extract_h3_quoted_dialogue(source)
        or (not dialogue_forbidden(speech_context) and (conversation_brief(speech_context) or re.search(
            r"\b(?:say|says|speak|speaks|talk|talks|discuss|discusses|discussion|"
            r"argue|argues|announce|announces|ask|asks|reply|replies|tell|tells|"
            r"conversation|dialogue)\b",
            speech_context,
            flags=re.IGNORECASE,
        )))
    )


def _extract_h3_dialogue_blocks(text: str) -> list[str]:
    import re
    return [
        match.strip()
        for match in re.findall(
            r"<d>\s*\[[^\]]+\]\s*((?:(?!<d>).)*?)\s*</d>",
            normalize_h3_dialogue_tags(text),
            flags=re.DOTALL,
        )
        if match.strip()
    ]


def _extract_h3_dialogue_entries(text: str) -> list[tuple[str, str]]:
    import re
    return [
        (_canonical_h3_language_tag(language), words.strip())
        for language, words in re.findall(
            r"<d>\s*\[([^\]]+)\]\s*((?:(?!<d>).)*?)\s*</d>",
            normalize_h3_dialogue_tags(text),
            flags=re.DOTALL | re.IGNORECASE,
        )
        if words.strip()
    ]


def _h3_dialogue_schedule(prompt: str, duration_seconds: Optional[float]) -> tuple[float, float, float]:
    """Choose an early bounded speech interval and leave useful silent action around it."""
    from services.dialogue_timing import (
        DIALOGUE_DEFAULT_WORDS_PER_SECOND,
        h3_dialogue_schedule,
    )

    duration = max(2.0, float(duration_seconds or 8.0))
    quotes = _extract_h3_quoted_dialogue(prompt)
    if quotes:
        word_count = sum(len(line.split()) for line in quotes)
    else:
        # Without a supplied script, allow the default speech pace to use the
        # available clip. The writing guide reserves any requested action time.
        word_count = max(1, int(duration * DIALOGUE_DEFAULT_WORDS_PER_SECOND))
    return h3_dialogue_schedule(word_count, duration)


def _build_h3_timed_silence_clause(prompt: str, duration_seconds: Optional[float]) -> str:
    if not _h3_requests_speech(prompt):
        return ""
    duration, start, end = _h3_dialogue_schedule(prompt, duration_seconds)
    return (
        f"From 0.00 to {start:.2f} seconds, show active scene-appropriate nonverbal action rather "
        "than idle staring; every mouth stays completely closed and the audio contains no human "
        "voice. Begin the first tagged line at approximately "
        f"{start:.2f} seconds and finish all tagged dialogue by approximately {end:.2f} seconds. "
        f"From {end:.2f} to {duration:.2f} seconds, fill the remaining timeline with concrete "
        "nonverbal action, reactions, camera development, ambience, and synchronized practical "
        "effects. Outside the tagged interval there are no voices, whispers, grunts, audible "
        "breathing, or speech-like vocalizations, and every mouth remains closed."
    )


def _build_h3_dialogue_requirement(
    prompt: str,
    duration_seconds: Optional[float] = None,
    planning_style: str = "faithful",
) -> str:
    from services.dialogue_timing import (
        DIALOGUE_DEFAULT_WORDS_PER_SECOND,
        DIALOGUE_MAX_WORDS_PER_SECOND,
    )

    from services.dialogue_writing import dialogue_forbidden, only_supplied_dialogue_requested

    allow_additions = (
        planning_style in {"creative", "adaptive"} and not dialogue_forbidden(prompt)
        and not only_supplied_dialogue_requested(prompt)
    )
    if planning_style == "adaptive":
        from services.adaptive_enhancement import adaptive_dialogue_expansion_requested
        allow_additions = adaptive_dialogue_expansion_requested(prompt)
    quotes = _extract_h3_quoted_dialogue(prompt)
    language = _detect_h3_dialogue_language(prompt)
    timed_clause = _build_h3_timed_silence_clause(prompt, duration_seconds)
    if allow_additions:
        timed_clause = (
            f"Use the full {duration_seconds or 8:g}-second clip. Calculate the speech interval from "
            "ALL authored spoken words at 2.8 words per second, allowing up to 3. "
            "State approximate start and end times; assign closed mouths and no voices to any "
            "nonverbal intervals before or after speech. Never calculate the ending from only the "
            "user's original quotes when additional dialogue has been authored."
        )
    if planning_style == "adaptive":
        timed_clause = (
            f"Fit the complete spoken script inside {duration_seconds or 8:g} seconds at "
            "2.8 words per second, never above 3, leaving room for requested action and pauses. "
            "Place each line beside its speaker and the action at that point in the timeline. "
            "Describe only the visible reaction of listeners. Do not copy scheduling instructions "
            "or artificial closed-mouth intervals into the finished prompt."
        )
    if quotes:
        required = "\n".join(
            f"- REQUIRED VERBATIM: <d>[{language}] {line}</d>" for line in quotes
        )
        return (
            "IMMUTABLE H3 DIALOGUE CONTRACT: The user supplied the spoken lines below. "
            "Every line must appear verbatim inside a <d> block in the output; do not summarize, "
            "paraphrase, censor, or omit it. "
            + ("Creative mode may author supporting dialogue around these exact lines. " if allow_additions
               else "Do not add speech. ")
            + "Give each line a stable (S1), (S2), etc. "
            f"speaker outside its tag. Never repeat these words as ordinary quoted text in summary "
            f"or any other field.\n{required}\n{timed_clause}"
        )
    if _h3_requests_speech(prompt):
        return (
            "MANDATORY H3 DIALOGUE CONTRACT: The user explicitly requests speech but supplied no "
            "script. Write concise, meaningful dialogue that communicates the requested subject, "
            f"aiming for {DIALOGUE_DEFAULT_WORDS_PER_SECOND:g} words per second during speech and "
            f"allowing up to {DIALOGUE_MAX_WORDS_PER_SECOND:g}. Leave time for requested action "
            "and pauses; do not pad dialogue to fill the budget. "
            f"Use stable speaker IDs and one or more <d>[{language}] literal words</d> blocks. "
            "Writing only 'speaks', 'talks', or 'they discuss' makes the output invalid. "
            f"{timed_clause}"
        )
    if dialogue_forbidden(prompt):
        return (
            "SILENT H3 DIALOGUE CONTRACT: The user requested no dialogue. "
            "Do not add <d> blocks, spoken lines, speaker descriptions as speech, "
            "or narration. Preserve the requested music, ambience, and visual action."
        )
    return ""


def _h3_dialogue_comparison_text(value: str) -> str:
    """Ignore layout whitespace without changing spoken words or punctuation."""
    return " ".join(str(value or "").split())


def _h3_dialogue_words_pattern(value: str) -> str:
    """Match incidental line wrapping or spacing inside an exact speech span."""
    import re
    return r"\s+".join(re.escape(word) for word in str(value or "").split())


def _h3_dialogue_contract_satisfied(prompt: str, result: str) -> bool:
    import re
    from services.dialogue_writing import dialogue_forbidden
    quotes = _extract_h3_quoted_dialogue(prompt)
    blocks = _extract_h3_dialogue_blocks(result)
    entries = _extract_h3_dialogue_entries(result)
    language = _detect_h3_dialogue_language(prompt)
    has_speaker_id = bool(re.search(r"\(S\d+\)", str(result or "")))
    if quotes:
        return has_speaker_id and all(
            any(
                entry_language == language
                and _h3_dialogue_comparison_text(words) == _h3_dialogue_comparison_text(line)
                for entry_language, words in entries
            )
            for line in quotes
        )
    if dialogue_forbidden(prompt):
        return not blocks
    if _h3_requests_speech(prompt):
        return has_speaker_id and bool(blocks) and all(
            entry_language == language for entry_language, _words in entries
        )
    return True


_H3_AMBIGUOUS_SPEAKER_NAMES = {
    "he", "her", "him", "his", "it", "narrator", "person", "she",
    "someone", "speaker", "they", "them", "their", "voice", "we", "you",
}


def _unambiguous_h3_context_dialogue_entries(text: str) -> list[dict] | None:
    """Return exact dialogue only when every turn has one explicit named owner."""

    import re

    entries = _extract_h3_source_dialogue_entries(text)
    if not entries:
        return None
    normalized_words = [str(entry.get("words") or "").strip() for entry in entries]
    if len(set(normalized_words)) != len(normalized_words):
        return None
    for entry in entries:
        # Adaptive dialogue drafting feeds the frame writer an application-owned
        # script in the form ``Nia (S1) says, <d>...</d>``.  The general owner
        # resolver can otherwise mistake the marker itself (``S1``) for a name.
        # Recover only this adjacent, explicit form; looser attribution remains
        # subject to the conservative checks below.
        start = int(entry.get("start") or 0)
        line_prefix = str(text or "")[max(0, start - 180):start]
        line_prefix = re.split(r"[.!?;\r\n]", line_prefix)[-1]
        explicit_owner = re.search(
            r"([A-Z][A-Za-z0-9_'’-]*(?:\s+[A-Z][A-Za-z0-9_'’-]*){0,3})\s*"
            r"(?:\(S(\d+)\)\s*(?:[,—:-]\s*)?(?i:say|says|said|speak|speaks|reply|"
            r"replies|answer|answers|ask|asks|exclaim|exclaims)|"
            r"(?i:say|says|said|speak|speaks|reply|replies|answer|answers|ask|asks|"
            r"exclaim|exclaims)\s*[:,]?\s*\(S(\d+)\))\s*[:,]?\s*$",
            line_prefix,
        )
        if explicit_owner:
            entry["speaker"] = explicit_owner.group(1).strip()
            entry["speaker_id"] = int(explicit_owner.group(2) or explicit_owner.group(3))
        speaker = str(entry.get("speaker") or "").strip()
        if not speaker or speaker.casefold() in _H3_AMBIGUOUS_SPEAKER_NAMES:
            return None
        prefix = str(text or "")[max(0, start - 220):start]
        clause = re.split(r"[.!?;\r\n]", prefix)[-1]
        # Nearest-name inference intentionally handles "Lena turns to Priya and
        # says", but it must not collapse a compound vocal subject to Priya.
        if re.search(
            r"\b[A-Z][A-Za-z0-9_'’-]*(?:\s+[A-Z][A-Za-z0-9_'’-]*){0,3}"
            r"\s*(?:,\s*)?(?:and|AND|&)\s+"
            r"[A-Z][A-Za-z0-9_'’-]*(?:\s+[A-Z][A-Za-z0-9_'’-]*){0,3}"
            r"[^.!?;\r\n]{0,80}\b(?i:say|says|said|speak|speaks|reply|replies|"
            r"answer|answers|ask|asks|exclaim|exclaims)\b",
            clause,
        ):
            return None
    return entries


def _h3_pronoun_turn_keeps_previous_named_owner(
    result: str,
    entry: dict,
    expected_owner: str,
) -> bool:
    """Prove a narrow pronoun continuation without guessing speaker identity.

    This covers a common sound frame draft: ``Theo ... his umbrella. He looks
    at Mina and says <d>...</d>``.  Requiring the preceding sentence to start
    with the expected owner and contain the matching possessive avoids binding
    ambiguous ``he/she/they`` turns or a line visibly delivered by someone else.
    """

    import re

    source = str(result or "")
    start = int(entry.get("start") or 0)
    before = source[:start]
    sentence_parts = re.split(r"(?<=[.!?])\s+|[\r\n]+", before)
    current = sentence_parts[-1].strip() if sentence_parts else ""
    current = re.sub(r"\(S\d+\)\s*$", "", current, flags=re.IGNORECASE).rstrip()
    previous = sentence_parts[-2].strip() if len(sentence_parts) >= 2 else ""
    vocal = re.search(
        r"^(He|She|They)\b[^.!?;\r\n]{0,140}\b"
        r"(?i:say|says|said|speak|speaks|reply|replies|answer|answers|ask|asks|"
        r"exclaim|exclaims)\s*[:,]?\s*$",
        current,
    )
    if not vocal or not previous:
        return False
    if re.search(
        r"\b[A-Z][A-Za-z0-9_'’-]*(?:\s+[A-Z][A-Za-z0-9_'’-]*){0,3}\s+"
        r"(?i:say|says|said|speak|speaks|reply|replies|answer|answers|ask|asks|"
        r"exclaim|exclaims)\s*[:,]?\s*$",
        current,
    ):
        return False
    owner = re.escape(str(expected_owner or "").strip())
    if not owner or not re.search(
        rf"(?:^|:\s*\[Shot\s+\d+\]\s*){owner}\b",
        previous,
        flags=re.IGNORECASE,
    ):
        return False
    owner_tokens = {
        token.casefold()
        for token in re.findall(r"[A-Z][A-Za-z0-9_'’-]*", str(expected_owner or ""))
    }
    other_names = [
        token
        for token in re.findall(r"\b[A-Z][A-Za-z0-9_'’-]*\b", previous)
        if token.casefold() not in owner_tokens and token.casefold() != "shot"
    ]
    if other_names:
        return False
    pronoun = vocal.group(1).casefold()
    anonymous_people = {
        "he": r"\b(?:man|boy|male|guy|gentleman)\b",
        "she": r"\b(?:woman|girl|female|lady)\b",
        "they": r"\b(?:people|persons?|adults?|children|pair|couple|group)\b",
    }[pronoun]
    if re.search(anonymous_people, previous, flags=re.IGNORECASE):
        return False
    possessive = {"he": r"\b(?:he|him|his)\b", "she": r"\b(?:she|her|hers)\b", "they": r"\b(?:they|them|their|theirs)\b"}[pronoun]
    return bool(re.search(possessive, previous, flags=re.IGNORECASE))


def _h3_context_explicit_source_id_plan(
    source_entries: list[dict],
    result: str,
) -> list[tuple[int, int | None]] | None:
    """Bind a complete tagged sequence from local explicit IDs and source map.

    This runs before the broad prose cue scanner so cast lists elsewhere in a
    shot cannot make a local, stable S-number attribution ambiguous. It only
    accepts a complete exact sequence and rejects names that resolve to a
    different source speaker.
    """
    import re

    text = str(result or "")
    matches = list(re.finditer(
        r"<d>\s*\[([^\]\r\n]+)\]\s*((?:(?!<d>).)*?)\s*</d>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ))
    if not source_entries or len(matches) != len(source_entries):
        return None

    source_owner_by_id: dict[int, set[str]] = {}
    alias_ids: dict[str, set[int]] = {}

    def normalized_name(value: str) -> str:
        name = re.sub(r"\s+", " ", str(value or "")).strip().casefold()
        return re.sub(r"^(?:the|a|an)\s+", "", name)

    for entry in source_entries:
        try:
            speaker_id = int(entry.get("speaker_id") or 0)
        except (TypeError, ValueError):
            return None
        owner = str(entry.get("speaker") or "").strip()
        if speaker_id <= 0 or not owner:
            return None
        owner_key = normalized_name(owner)
        source_owner_by_id.setdefault(speaker_id, set()).add(owner_key)
        alias_ids.setdefault(owner_key, set()).add(speaker_id)
        first_name = owner_key.split(" ", 1)[0]
        alias_ids.setdefault(first_name, set()).add(speaker_id)
    if any(len(owners) != 1 for owners in source_owner_by_id.values()):
        return None

    speech_verbs = (
        r"say|says|said|speak|speaks|spoke|ask|asks|asked|answer|answers|answered|"
        r"reply|replies|replied|respond|responds|responded|whisper|whispers|whispered|"
        r"murmur|murmurs|murmured|quip|quips|quipped|state|states|stated|tell|tells|"
        r"told|announce|announces|announced|exclaim|exclaims|exclaimed|"
        r"shout|shouts|shouted|deliver|delivers|delivered"
    )
    name_id_pattern = re.compile(
        r"(?P<name>[A-Z][A-Za-z0-9_'’-]*(?:\s+[A-Z][A-Za-z0-9_'’-]*){0,3})\s*"
        r"\(S(?P<speaker_id>\d+)\)",
    )

    def source_alias_mentions(value: str) -> list[tuple[int, int, set[int]]]:
        """Find non-overlapping known speaker aliases in one local clause."""
        mentions: list[tuple[int, int, set[int]]] = []
        for alias in sorted(alias_ids, key=len, reverse=True):
            pattern = rf"(?<![\w]){re.escape(alias)}(?![\w])"
            for found in re.finditer(pattern, value, flags=re.IGNORECASE):
                if any(
                    found.start() < end and start < found.end()
                    for start, end, _ in mentions
                ):
                    continue
                mentions.append((found.start(), found.end(), set(alias_ids[alias])))
        return sorted(mentions, key=lambda item: item[0])

    plan: list[tuple[int, int | None]] = []
    cursor = 0
    speakers = [str(entry.get("speaker") or "").strip() for entry in source_entries]

    for expected, match in zip(source_entries, matches):
        expected_id = int(expected.get("speaker_id") or 0)
        if (
            _canonical_h3_language_tag(match.group(1) or "")
            != _canonical_h3_language_tag(expected.get("language") or "")
            or (match.group(2) or "").strip() != str(expected.get("words") or "").strip()
        ):
            return None

        # Restrict the evidence to this tag's local span, then split off the
        # speech clause and at most its immediately preceding sentence. Decimal
        # timestamps such as 2.50 seconds are not sentence boundaries.
        local = text[cursor:match.start()][-700:]
        clauses = [part.strip() for part in re.split(
            r"(?<!\d)\.(?!\d)|[!?;\r\n]+", local,
        ) if part.strip()]
        if not clauses:
            return None
        speech_clause = clauses[-1].rstrip(" ,:")
        owner_evidence_clause = speech_clause
        terminal_id = re.search(r"\(S(?P<speaker_id>\d+)\)\s*$", speech_clause)
        if terminal_id and int(terminal_id.group("speaker_id")) == expected_id:
            # A canonical adjacent marker is attribution metadata, not a
            # second action subject/reference. Keep the original text for the
            # adjacency check below, but exclude this validated marker while
            # identifying the speaker from the surrounding local clause.
            owner_evidence_clause = speech_clause[:terminal_id.start()].rstrip(" ,:")
        owner_id: int | None = None
        explicit_id_anchor = False
        named_cue_anchor = False
        pronoun_id_anchor = False
        pronoun_name_anchor = False

        # First prefer an explicit ID immediately attached to a speech verb.
        direct_id = re.search(
            rf"\bS(?P<speaker_id>\d+)\b\s*(?P<verb>{speech_verbs})\b"
            rf"[^.!?;\r\n]{{0,100}}$",
            owner_evidence_clause,
            flags=re.IGNORECASE,
        )
        if direct_id:
            owner_id = int(direct_id.group("speaker_id"))
            explicit_id_anchor = True
        else:
            # Some writers put the name and ID before an action clause rather
            # than directly before the speech verb: “Michael (S2) ... replies”.
            # Accept only one such local named-ID anchor with a speech verb.
            named_id_cues = list(name_id_pattern.finditer(owner_evidence_clause))
            if len(named_id_cues) == 1 and re.search(
                rf"\b(?:{speech_verbs})\b[^.!?;\r\n]*$",
                owner_evidence_clause[named_id_cues[0].end():],
                flags=re.IGNORECASE,
            ):
                owner_id = int(named_id_cues[0].group("speaker_id"))
                explicit_id_anchor = True

        if owner_id is None:
            # Qwen-style clauses often keep the speaker as the subject of an
            # action before a coordinated speech verb: “S1 turns to S2 and asks”.
            leading_id = re.match(
                r"^\s*(?:At\s+\d+(?:\.\d+)?\s+seconds?,\s*)?"
                r"S(?P<speaker_id>\d+)\b(?P<tail>[^.!?;\r\n]{0,180})$",
                owner_evidence_clause,
                flags=re.IGNORECASE,
            )
            if leading_id and re.search(
                rf"\b(?:and|then)\s+(?:{speech_verbs})\b[^.!?;\r\n]*$",
                leading_id.group("tail"),
                flags=re.IGNORECASE,
            ):
                # Other IDs in the action clause are only safe as explicit
                # objects (for example, “turns to S2”); a second subject makes
                # the attribution ambiguous.
                refs = list(re.finditer(r"\bS(\d+)\b", leading_id.group("tail"), re.I))
                if all(
                    re.search(
                        r"\b(?:to|toward|towards|at|with|for|from|near|beside)\s*$",
                        leading_id.group("tail")[:ref.start()],
                        flags=re.IGNORECASE,
                    )
                    for ref in refs
                ):
                    owner_id = int(leading_id.group("speaker_id"))
                    explicit_id_anchor = True

        local_cues, local_cues_ambiguous = _h3_named_dialogue_speaker_cues(
            owner_evidence_clause, speakers,
        )
        if owner_id is None and not local_cues_ambiguous and len(local_cues) == 1:
            cue_ids = alias_ids.get(
                normalized_name(str(local_cues[0].get("speaker") or "")), set(),
            )
            if len(cue_ids) == 1:
                owner_id = next(iter(cue_ids))
                named_cue_anchor = True

        if owner_id is None:
            # A pronoun can inherit only a stable ID or a unique source-named
            # subject from the immediately preceding local clause.
            pronoun_cue = re.match(
                rf"^\s*(?:he|she|they)\b[^.!?;\r\n]{{0,160}}"
                rf"\b(?:{speech_verbs})\b[^.!?;\r\n]*$",
                owner_evidence_clause,
                flags=re.IGNORECASE,
            )
            if pronoun_cue and not local_cues and len(clauses) >= 2:
                previous_clause = clauses[-2]
                prior_id_matches = list(re.finditer(
                    r"\bS(?P<speaker_id>\d+)\b", previous_clause,
                    flags=re.IGNORECASE,
                ))
                if len({int(item.group("speaker_id")) for item in prior_id_matches}) == 1:
                    # The sole ID must identify the previous clause's subject,
                    # not merely an object mentioned there (“looks at S1”).
                    subject_prefix = previous_clause[:prior_id_matches[0].start()]
                    subject_prefix = re.sub(
                        r"^\s*(?:</d>\s*)?(?:At\s+\d+(?:\.\d+)?\s+seconds?,\s*)?",
                        "",
                        subject_prefix,
                        flags=re.IGNORECASE,
                    )
                    subject_prefix = re.sub(r"\s*\($", "", subject_prefix)
                    if re.fullmatch(
                        r"(?:|(?:(?:the|a|an)\s+)?"
                        r"[A-Z][A-Za-z0-9_'’-]*(?:\s+[A-Z][A-Za-z0-9_'’-]*){0,3}\s*)",
                        subject_prefix,
                        flags=re.IGNORECASE,
                    ):
                        owner_id = int(prior_id_matches[0].group("speaker_id"))
                        pronoun_id_anchor = True
                if owner_id is None:
                    previous_subject = re.sub(
                        r"^\s*(?:</d>\s*)?(?:At\s+\d+(?:\.\d+)?\s+seconds?,\s*)?",
                        "",
                        previous_clause,
                        flags=re.IGNORECASE,
                    )
                    previous_subject = re.sub(
                        r"^(?:the|a|an)\s+", "", previous_subject,
                        flags=re.IGNORECASE,
                    )
                    mentions = source_alias_mentions(previous_subject)
                    leading = [item for item in mentions if item[0] == 0]
                    mentioned_ids = {
                        speaker_id for _, _, ids in mentions for speaker_id in ids
                    }
                    if len(leading) == 1 and len(mentioned_ids) == 1:
                        leading_ids = leading[0][2]
                        if len(leading_ids) == 1 and leading_ids == mentioned_ids:
                            owner_id = next(iter(leading_ids))
                            pronoun_name_anchor = True

        if owner_id != expected_id:
            return None

        # A nearby explicit character name must resolve to the source owner
        # for its ID. The source aliases also cover descriptive role labels
        # such as “The Anxious Passenger”; an unrelated name must not borrow
        # an otherwise-correct numeric ID.
        local_anchor = " ".join(clauses[-2:])
        for name_match in name_id_pattern.finditer(local_anchor):
            anchor_id = int(name_match.group("speaker_id"))
            if anchor_id != owner_id:
                continue
            candidates = alias_ids.get(normalized_name(name_match.group("name")), set())
            if candidates != {owner_id}:
                return None

        if (
            local_cues_ambiguous
            and not (
                pronoun_id_anchor or explicit_id_anchor
                or named_cue_anchor or pronoun_name_anchor
            )
        ) or len(local_cues) > 1:
            return None
        for cue in local_cues:
            cue_ids = alias_ids.get(normalized_name(str(cue.get("speaker") or "")), set())
            if cue_ids and cue_ids != {owner_id}:
                return None
            if cue.get("speaker_id") and int(cue["speaker_id"]) != owner_id:
                return None

        prefix_start = max(cursor, match.start() - 180)
        prefix = text[prefix_start:match.start()]
        boundary = max((prefix.rfind(char) for char in ".!?;\r\n"), default=-1)
        prefix = prefix[boundary + 1:]
        adjacent_ids = [
            int(first or second)
            for first, second in re.findall(
                r"(?:\(S(\d+)\)\s*(?:[,—:-]\s*)?(?i:say|says|said|speak|speaks|"
                r"reply|replies|answer|answers|ask|asks|exclaim|exclaims)\s*[:,]?|"
                r"\(S(\d+)\))\s*$",
                prefix,
            )
        ]
        if len(adjacent_ids) > 1 or any(speaker_id != owner_id for speaker_id in adjacent_ids):
            return None
        existing_id = adjacent_ids[0] if adjacent_ids else None
        plan.append((match.start(), existing_id))
        cursor = match.end()

    return plan


def _h3_context_speaker_binding_plan(
    prompt: str,
    result: str,
) -> list[tuple[int, int | None]] | None:
    """Pair exact base-H3 dialogue blocks with proven source speaker IDs."""

    import re

    source_entries = _unambiguous_h3_context_dialogue_entries(prompt)
    if source_entries is None:
        return None
    explicit_id_plan = _h3_context_explicit_source_id_plan(source_entries, result)
    if explicit_id_plan is not None:
        return explicit_id_plan
    result_entries = _unambiguous_h3_context_dialogue_entries(result)
    expected_words = [str(entry["words"]).strip() for entry in source_entries]
    if result_entries is None:
        # A coordinated clause such as ``Ron watches the bird, then speaks``
        # can be proven by the local compiler even when the older natural-
        # language owner resolver cannot recover Ron after a numeric timestamp.
        # Recheck each exact tag against source order, local named cues, and its
        # adjacent stable ID before accepting that deterministic compilation.
        matches = list(re.finditer(
            r"<d>\s*\[([^\]\r\n]+)\]\s*((?:(?!<d>).)*?)\s*</d>",
            str(result or ""),
            flags=re.DOTALL | re.IGNORECASE,
        ))
        if len(matches) != len(source_entries):
            return None
        speakers = [str(entry.get("speaker") or "").strip() for entry in source_entries]
        plan: list[tuple[int, int | None]] = []
        cursor = 0
        for expected, match in zip(source_entries, matches):
            if (
                _canonical_h3_language_tag(match.group(1) or "")
                != _canonical_h3_language_tag(expected.get("language") or "")
                or (match.group(2) or "").strip() != str(expected["words"]).strip()
            ):
                return None
            segment = str(result or "")[cursor:match.start()]
            cues, ambiguous = _h3_named_dialogue_speaker_cues(segment, speakers)
            if ambiguous or len(cues) > 1:
                return None
            if cues:
                cue = cues[0]
                if cue["speaker"].casefold() != str(expected["speaker"]).casefold():
                    return None
            declared_ids = [
                int(cues[0]["speaker_id"])
            ] if cues and cues[0].get("speaker_id") else []
            immediate_id = re.search(
                r"\(S(\d+)\)\s*(?:[,—:-]\s*)?$",
                segment.rstrip(),
                flags=re.IGNORECASE,
            )
            if immediate_id:
                declared_ids.append(int(immediate_id.group(1)))
            expected_id = int(expected.get("speaker_id") or 0)
            if not expected_id or any(speaker_id != expected_id for speaker_id in declared_ids):
                return None
            plan.append((match.start(), declared_ids[0] if declared_ids else None))
            cursor = match.end()
        trailing_cues, ambiguous = _h3_named_dialogue_speaker_cues(
            str(result or "")[cursor:], speakers,
        )
        if ambiguous or trailing_cues:
            return None
        return plan
    if len(result_entries) != len(source_entries):
        return None
    if [_h3_dialogue_comparison_text(entry["words"]) for entry in result_entries] != [
        _h3_dialogue_comparison_text(words) for words in expected_words
    ]:
        return None
    matches = list(re.finditer(
        r"<d>\s*\[([^\]\r\n]+)\]\s*((?:(?!<d>).)*?)\s*</d>",
        str(result or ""),
        flags=re.DOTALL | re.IGNORECASE,
    ))
    if len(matches) != len(source_entries):
        return None
    for expected, match in zip(source_entries, matches):
        if (
            _canonical_h3_language_tag(match.group(1) or "")
            != _canonical_h3_language_tag(expected.get("language") or "")
            or (match.group(2) or "").strip() != str(expected["words"]).strip()
        ):
            return None

    def owner_matches(expected_owner: str, actual_owner: str) -> bool:
        expected_key = expected_owner.casefold()
        actual_key = actual_owner.casefold()
        if expected_key == actual_key:
            return True
        # Writers often shorten an explicitly scripted full name to its first
        # name in the visual prose. Accept that only when exactly one source
        # speaker has that prefix; shared first names remain unresolved.
        candidates = {
            str(entry.get("speaker") or "").strip().casefold()
            for entry in source_entries
            if (
                str(entry.get("speaker") or "").strip().casefold() == actual_key
                or str(entry.get("speaker") or "").strip().casefold().startswith(
                    actual_key + " "
                )
            )
        }
        return candidates == {expected_key}

    cursor = 0
    speakers = [str(entry.get("speaker") or "").strip() for entry in source_entries]
    for expected, actual, match in zip(source_entries, result_entries, matches):
        expected_owner = str(expected.get("speaker") or "").strip()
        actual_owner = str(actual.get("speaker") or "").strip()
        if not owner_matches(expected_owner, actual_owner):
            if not _h3_pronoun_turn_keeps_previous_named_owner(
                result,
                actual,
                expected_owner,
            ):
                segment = str(result or "")[cursor:match.start()]
                cues, ambiguous = _h3_named_dialogue_speaker_cues(segment, speakers)
                expected_id = int(expected.get("speaker_id") or 0)
                if (
                    ambiguous
                    or len(cues) != 1
                    or cues[0]["speaker"].casefold() != expected_owner.casefold()
                    or (cues[0].get("speaker_id") and int(cues[0]["speaker_id"]) != expected_id)
                    or any(
                        int(value) != expected_id
                        for value in re.findall(r"\(S(\d+)\)", segment, flags=re.IGNORECASE)
                    )
                ):
                    return None
        cursor = match.end()

    plan: list[tuple[int, int | None]] = []
    cursor = 0
    for expected, match in zip(source_entries, matches):
        language = _canonical_h3_language_tag(match.group(1) or "")
        if language != _canonical_h3_language_tag(expected.get("language") or ""):
            return None
        if _h3_dialogue_comparison_text(match.group(2)) != _h3_dialogue_comparison_text(expected["words"]):
            return None
        expected_id = int(expected.get("speaker_id") or 0)
        if expected_id <= 0:
            return None
        prefix_start = max(cursor, match.start() - 180)
        prefix = str(result or "")[prefix_start:match.start()]
        boundary = max((prefix.rfind(char) for char in ".!?;\r\n"), default=-1)
        prefix = prefix[boundary + 1:]
        # A character ID elsewhere in a long shot clause does not bind this
        # vocal event.  Accept only an ID attached to the immediate speaking
        # attribution; otherwise insert the proven source ID beside the tag.
        ids = [
            int(first or second)
            for first, second in re.findall(
                r"(?:\(S(\d+)\)\s*(?:[,—:-]\s*)?(?i:say|says|said|speak|speaks|"
                r"reply|replies|answer|answers|ask|asks|exclaim|exclaims)\s*[:,]?|"
                r"\(S(\d+)\))\s*$",
                prefix,
            )
        ]
        if len(ids) > 1 or (ids and ids[0] != expected_id):
            return None
        plan.append((match.start(), ids[0] if ids else None))
        cursor = match.end()
    return plan


def _repair_unambiguous_h3_context_speaker_ids(prompt: str, result: str) -> str:
    """Insert only missing speaker markers without rewriting base-H3 prose."""

    plan = _h3_context_speaker_binding_plan(prompt, result)
    if plan is None:
        return result
    source_entries = _unambiguous_h3_context_dialogue_entries(prompt) or []
    repaired = str(result or "")
    insertions = [
        (position, f"(S{int(entry['speaker_id'])}) ")
        for entry, (position, existing_id) in zip(source_entries, plan)
        if existing_id is None
    ]
    for position, marker in reversed(insertions):
        repaired = repaired[:position] + marker + repaired[position:]
    return repaired


def _h3_context_dialogue_binding_contract_satisfied(prompt: str, result: str) -> bool:
    """Validate every safely attributable base-H3 exact line's adjacent ID."""

    source_entries = _unambiguous_h3_context_dialogue_entries(prompt)
    if source_entries is None:
        return True
    plan = _h3_context_speaker_binding_plan(prompt, result)
    return bool(plan is not None and all(existing_id is not None for _, existing_id in plan))


def _h3_named_dialogue_speaker_cues(
    text: str,
    speakers: list[str],
) -> tuple[list[dict], bool]:
    """Find clear named speech cues while rejecting ambiguous attributions."""

    import re

    owners = list(dict.fromkeys(str(speaker or "").strip() for speaker in speakers))
    alias_owners: dict[str, set[str]] = {}
    for owner in owners:
        if not owner:
            continue
        alias_owners.setdefault(owner.casefold(), set()).add(owner)
        first = owner.split()[0].casefold()
        alias_owners.setdefault(first, set()).add(owner)
    aliases = {
        alias: next(iter(candidates))
        for alias, candidates in alias_owners.items()
        if len(candidates) == 1
    }
    ambiguous_aliases = {
        alias for alias, candidates in alias_owners.items() if len(candidates) > 1
    }
    if not aliases:
        return [], False

    alias_pattern = "|".join(
        re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)
    )
    named_alias = rf"(?<![\w])(?P<speaker>{alias_pattern})(?![\w])"
    core_verbs = (
        r"say|says|said|speak|speaks|spoke|ask|asks|asked|answer|answers|answered|"
        r"reply|replies|replied|respond|responds|responded|whisper|whispers|whispered|"
        r"murmur|murmurs|murmured|quip|quips|quipped|state|states|stated|tell|tells|"
        r"told|announce|announces|announced|exclaim|exclaims|exclaimed|"
        r"shout|shouts|shouted"
    )
    contextual_verbs = r"deliver|delivers|delivered|offer|offers|offered|add|adds|added|continue|continues|continued"
    speech_object = (
        r"\s+(?:his|her|their|the)\s+(?:spoken\s+)?"
        r"(?:line|words|response|reply|question|comment)\b"
    )
    direct_pattern = re.compile(
        rf"{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<verb>{core_verbs})\b",
        flags=re.IGNORECASE,
    )
    contextual_pattern = re.compile(
        rf"{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<verb>{contextual_verbs})\b"
        rf"(?:{speech_object}|\s*[,—:-]\s*(?=$|<d\b))",
        flags=re.IGNORECASE,
    )
    coordinated_pattern = re.compile(
        rf"(?:^|[.!?;\r\n])\s*(?:\[Shot\s+\d+\]\s*)?"
        rf"(?:At\s+\d+(?:\.\d+)?\s+seconds?,\s*)?"
        rf"{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?:(?![.!?;\r\n]).){{0,180}}?\s*,?\s*(?:then|and)\s+"
        rf"(?P<verb>{core_verbs})\b",
        flags=re.IGNORECASE,
    )
    # Some writers keep the named subject at the beginning of a clause, then
    # describe its action before a short speech cue (for example, "Ana ... as
    # she speaks" or "Bea ... before answering"). Bind only these bounded
    # same-clause forms. The subject must be a unique source alias, the cue
    # must lead directly into the tag, and a compound subject or an independent
    # coordinated pronoun clause remains ambiguous.
    clause_start = (
        r"(?:^|(?<=[.!?;\r\n]))\s*"
        r"(?:integrated_multimodal_description:\s*)?"
        r"(?:\[Shot\s+\d+\]\s*)?"
        r"(?:(?:At\s+\d+(?:\.\d+)?\s+seconds?|"
        r"From\s+\d+(?:\.\d+)?\s+to\s+\d+(?:\.\d+)?\s+seconds?),\s*)?"
    )
    tag_boundary = (
        r"\s*(?:,\s*)?(?:at\s+\d+(?:\.\d+)?\s+seconds?\s*)?"
        r"[:,]?\s*(?:\(S\d+\)\s*)?(?=<d\b|$)"
    )
    subject_as_pronoun = re.compile(
        rf"{clause_start}{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<bridge>(?:(?![.!?;\r\n]).){{0,220}}?)"
        rf"\s*,?\s+as\s+(?P<pronoun>he|she)\s+"
        rf"(?P<verb>{core_verbs})\b"
        rf"{tag_boundary}",
        flags=re.IGNORECASE,
    )
    subject_as_delivery = re.compile(
        rf"{clause_start}{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<bridge>(?:(?![.!?;\r\n]).){{0,220}}?)"
        rf"\s*,?\s+as\s+(?P<pronoun>he|she)\s+"
        rf"(?P<verb>deliver|delivers|delivered)\s+"
        rf"(?:his|her|their|the)(?:\s+[a-z][a-z'-]*){{0,4}}\s+"
        rf"(?:spoken\s+)?(?:line|words|response|reply|question|comment)\b"
        rf"(?:\s+[^.!?;\r\n]{{0,80}})?{tag_boundary}",
        flags=re.IGNORECASE,
    )
    subject_before_gerund = re.compile(
        rf"{clause_start}{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<bridge>(?:(?![.!?;\r\n]).){{0,220}}?)"
        rf"\s*,?\s+before\s+"
        rf"(?P<verb>answering|replying|responding|speaking|asking|whispering|"
        rf"murmuring|telling|stating|exclaiming)\b"
        rf"{tag_boundary}",
        flags=re.IGNORECASE,
    )
    subject_delivers_line = re.compile(
        rf"{clause_start}{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<bridge>(?:(?![.!?;\r\n]).){{0,220}}?)"
        rf"\s*,?\s+(?P<verb>deliver(?:ing|s|ed))\s+"
        rf"(?P<possessive>his|her|their|the)\s+"
        rf"(?:spoken\s+)?(?:line|words|response|reply|question|comment)\b"
        rf"(?:\s+[^.!?;\r\n]{{0,80}})?{tag_boundary}",
        flags=re.IGNORECASE,
    )
    subject_body_part_gerund = re.compile(
        rf"{clause_start}{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?(?:'|\u2019)s\s+"
        rf"(?:jaw|lips|mouth|eyes|gaze|expression|face|hand|shoulders)\b"
        rf"(?P<bridge>(?:(?![.!?;\r\n]).){{0,180}}?)"
        rf"\s*,?\s+(?P<verb>asking|answering|replying|responding|speaking|"
        rf"whispering|murmuring|telling|stating|exclaiming|shouting)\b"
        rf"{tag_boundary}",
        flags=re.IGNORECASE,
    )
    subject_lips_part_gerund = re.compile(
        rf"{clause_start}{named_alias}\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<bridge>(?:(?![.!?;\r\n]).){{0,180}}?)"
        rf"\s*,\s+(?:his|her|their)\s+(?:lips|mouth)\s+parting\s+to\s+"
        rf"(?P<verb>answer|reply|respond|speak|ask|whisper|murmur|tell|state|exclaim|shout)\b"
        rf"{tag_boundary}",
        flags=re.IGNORECASE,
    )
    compound_subject = re.compile(
        rf"^\s*(?:\[Shot\s+\d+\]\s*)?"
        rf"(?:{alias_pattern})\s*(?:,\s*)?(?:and|&)\s*"
        rf"(?:{alias_pattern})\b",
        flags=re.IGNORECASE,
    )
    compound_named_speech = re.compile(
        rf"(?<![\w])(?:{alias_pattern})\s*(?:,\s*)?(?:and|&)\s*"
        rf"(?:{alias_pattern})\b(?:(?![.!?;\r\n]).){{0,120}}?"
        rf"\b(?:{core_verbs}|asking|answering|replying|responding|speaking|"
        rf"whispering|murmuring|telling|stating|exclaiming|shouting)\b",
        flags=re.IGNORECASE,
    )
    nested_named_speech = re.compile(
        rf"(?<![\w])(?P<known>{alias_pattern})(?![\w])\s*(?:\(S(?P<known_id>\d+)\)\s*)?"
        rf"(?P<known_verb>{core_verbs})\b|"
        rf"(?P<unknown>(?<![\w])(?:(?-i:(?!(?:The|A|An|At|Then|And|But|They|He|She)\b)"
        rf"[A-Z][A-Za-z0-9_'’.-]*(?:\s+[A-Z][A-Za-z0-9_'’.-]*){{0,2}})"
        rf"|(?:the|a|an)\s+[A-Za-z][A-Za-z0-9_'’-]*))"
        rf"\s*(?:\(S(?P<unknown_id>\d+)\)\s*)?"
        rf"(?P<unknown_verb>(?i:{core_verbs}))\b",
        flags=re.IGNORECASE,
    )
    nested_named_delivery = re.compile(
        rf"(?<![\w])(?P<known>{alias_pattern})(?![\w])\s*(?:\(S(?P<known_id>\d+)\)\s*)?"
        rf"deliver(?:ing|s|ed){speech_object}|"
        rf"(?P<unknown>(?<![\w])(?:(?-i:(?!(?:The|A|An|At|Then|And|But|They|He|She)\b)"
        rf"[A-Z][A-Za-z0-9_'’.-]*(?:\s+[A-Z][A-Za-z0-9_'’.-]*){{0,2}})"
        rf"|(?:the|a|an)\s+[A-Za-z][A-Za-z0-9_'’-]*))"
        rf"\s*(?:\(S(?P<unknown_id>\d+)\)\s*)?"
        rf"deliver(?:ing|s|ed){speech_object}",
        flags=re.IGNORECASE,
    )
    candidates: list[dict] = []
    source = str(text or "")
    ambiguous_cue = False
    for pattern in (direct_pattern, contextual_pattern, coordinated_pattern):
        for match in pattern.finditer(source):
            if pattern is coordinated_pattern and compound_subject.search(
                source[match.start("speaker"):match.end()]
            ):
                continue
            candidates.append({
                "start": match.start("speaker"),
                "end": match.end(),
                "speaker": aliases[match.group("speaker").casefold()],
                "speaker_id": int(match.group("speaker_id"))
                if match.group("speaker_id") else None,
                "broad_subject": pattern is coordinated_pattern,
            })

    for pattern in (
        subject_as_pronoun,
        subject_as_delivery,
        subject_before_gerund,
        subject_delivers_line,
        subject_body_part_gerund,
        subject_lips_part_gerund,
    ):
        for match in pattern.finditer(source):
            clause_start_index = match.start("speaker")
            clause_end_index = match.end()
            clause = source[clause_start_index:clause_end_index]
            if compound_subject.search(clause):
                continue
            # "Ana turns toward Bea, then she speaks" starts a new, ambiguous
            # pronoun clause. Do not carry the first subject across that
            # coordination merely because its name is nearby.
            if re.search(r"\b(?:and|then)\s+(?:as\s+)?(?:he|she)\b", clause, flags=re.IGNORECASE):
                continue
            # A participle after another named character can describe that
            # object rather than the initial subject ("Ron watches Michael
            # delivering his line"). The observed delivery form is accepted
            # only while its speaker remains the sole named subject in-clause.
            if pattern is subject_delivers_line and any(
                re.search(rf"(?<![\w]){re.escape(alias)}(?![\w])", clause, flags=re.IGNORECASE)
                for alias in alias_owners
                if aliases.get(alias, "").casefold() != match.group("speaker").casefold()
            ):
                continue
            candidates.append({
                "start": match.start("speaker"),
                "end": match.end(),
                "speaker": aliases[match.group("speaker").casefold()],
                "speaker_id": int(match.group("speaker_id"))
                if match.group("speaker_id") else None,
                "subject_bound": True,
                "broad_subject": True,
            })

    # A broad subject span exists to recognize a named subject plus a local
    # speech clause. It must not hide another explicit speaker cue inside that
    # span (including a named person the source cast does not recognize).
    for cue in candidates:
        if not cue.get("broad_subject"):
            continue
        clause = source[cue["start"]:cue["end"]]
        for nested_pattern in (nested_named_speech, nested_named_delivery):
            for nested in nested_pattern.finditer(clause):
                token = nested.group("known") or nested.group("unknown") or ""
                nested_owner = aliases.get(token.casefold())
                if not nested_owner or nested_owner.casefold() != cue["speaker"].casefold():
                    ambiguous_cue = True
                    break
                nested_id = nested.group("known_id") or nested.group("unknown_id")
                if nested_id and cue.get("speaker_id") and int(nested_id) != int(cue["speaker_id"]):
                    ambiguous_cue = True
                    break
            if ambiguous_cue:
                break

    # `offers a smile` and similar visual actions are not speech cues. These
    # verbs count only with a speech object or when they lead directly into a
    # dialogue tag. This keeps the exact-tag source-order path available.
    generic_names = (
        r"(?:(?-i:[A-Z][A-Za-z0-9_'’-]*(?:\s+[A-Z][A-Za-z0-9_'’-]*){0,3})|"
        r"(?:the|a|an)\s+(?!(?:and|or|but|then|as|while|before|after|because)\b)"
        r"[a-z][A-Za-z0-9_'’-]*)"
    )
    generic_direct = re.compile(
        rf"(?<![\w])(?P<speaker>{generic_names})(?![\w])\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<verb>{core_verbs})\b",
        flags=re.IGNORECASE,
    )
    generic_contextual = re.compile(
        rf"(?<![\w])(?P<speaker>{generic_names})(?![\w])\s*(?:\(S(?P<speaker_id>\d+)\)\s*)?"
        rf"(?P<verb>{contextual_verbs})\b"
        rf"(?:{speech_object}|\s*[,—:-]\s*(?=$|<d\b))",
        flags=re.IGNORECASE,
    )
    pronoun_cue = re.compile(
        rf"\b(?:he|she|they|we|you|someone|somebody|the man|the woman)\b"
        rf"[^.!?;\r\n]{{0,100}}\b(?:{core_verbs})\b|"
        rf"\b(?:he|she|they|we|you|someone|somebody|the man|the woman)\b"
        rf"[^.!?;\r\n]{{0,100}}\b(?:{contextual_verbs})\b{speech_object}",
        flags=re.IGNORECASE,
    )
    concatenated_alias = re.compile(
        rf"(?<![\w])(?:{alias_pattern})(?:{core_verbs})\b",
        flags=re.IGNORECASE,
    )
    ambiguous_cue = ambiguous_cue or bool(concatenated_alias.search(source))
    ambiguous_cue = ambiguous_cue or bool(compound_named_speech.search(source))
    recognized_spans = [(cue["start"], cue["end"]) for cue in candidates]
    for pattern in (generic_direct, generic_contextual):
        for match in pattern.finditer(source):
            if any(start <= match.start("speaker") < end for start, end in recognized_spans):
                continue
            candidate = match.group("speaker").strip().casefold()
            if candidate in ambiguous_aliases or candidate not in aliases:
                ambiguous_cue = True
    for match in pronoun_cue.finditer(source):
        if not any(start <= match.start() < end for start, end in recognized_spans):
            ambiguous_cue = True

    # Two attributions in the prose immediately before one line are not
    # collapsed into a guess. Callers decide whether separate turns provide
    # enough evidence to bind each exact tag.
    candidates.sort(key=lambda cue: (cue["start"], cue["end"]))
    deduped: list[dict] = []
    for cue in candidates:
        if deduped and (
            cue["start"] == deduped[-1]["start"]
            and cue["speaker"].casefold() == deduped[-1]["speaker"].casefold()
            and cue["speaker_id"] == deduped[-1]["speaker_id"]
        ):
            continue
        deduped.append(cue)
    return deduped, ambiguous_cue


def _compile_adaptive_h3_dialogue(
    prompt: str,
    result: str,
    *,
    require_existing_tags: bool = False,
) -> str:
    """Compile validated locked dialogue at its authored speech position.

    Adaptive scripts may compile complete named cues into native tags. Direct
    locked dialogue may bind only an already complete, exact ordered tag list.
    Both paths refuse visible speaker, ID, language, or wording conflicts.
    """
    import re

    source_entries = _unambiguous_h3_context_dialogue_entries(prompt)
    if not source_entries:
        return result
    if any(not entry.get("speaker_id") or not entry.get("speaker") for entry in source_entries):
        return result

    body_match = re.search(
        r"(?ms)^\s*integrated_multimodal_description\s*:(.*?)"
        r"(?=^\s*overall_soundscape\s*:)" ,
        str(result or ""),
    )
    if not body_match:
        return result
    body = body_match.group(1)
    tag_matches = list(re.finditer(
        r"<d>\s*\[([^\]\r\n]+)\]\s*((?:(?!<d>).)*?)\s*</d>",
        body, flags=re.DOTALL | re.IGNORECASE,
    ))
    if require_existing_tags and not tag_matches:
        return result

    speakers = [str(entry["speaker"]).strip() for entry in source_entries]
    tag_ranges = [(match.start(), match.end()) for match in tag_matches]
    if tag_matches:
        turn_cues = []
        segment_start = 0
        for match in tag_matches:
            segment = body[segment_start:match.start()]
            segment_cues, ambiguous = _h3_named_dialogue_speaker_cues(segment, speakers)
            if ambiguous or len(segment_cues) > 1:
                return result
            cue = dict(segment_cues[0]) if segment_cues else None
            if cue:
                cue["start"] += segment_start
                cue["end"] += segment_start
            turn_cues.append(cue)
            segment_start = match.end()
        trailing_cues, ambiguous = _h3_named_dialogue_speaker_cues(
            body[segment_start:], speakers,
        )
        if ambiguous or trailing_cues:
            return result
        cues = [cue for cue in turn_cues if cue is not None]
        cues_by_turn = turn_cues
    else:
        cues, ambiguous = _h3_named_dialogue_speaker_cues(body, speakers)
        if ambiguous:
            return result
        cues_by_turn = []

    def explicit_ids_conflict(matches) -> bool:
        previous_end = 0
        for entry, match in zip(source_entries, matches):
            prefix = body[max(previous_end, match.start() - 220):match.start()]
            boundary = max((prefix.rfind(char) for char in ".!?;:\r\n"), default=-1)
            prefix = prefix[boundary + 1:]
            ids = re.findall(r"\(S(\d+)\)", prefix, flags=re.IGNORECASE)
            if ids and int(ids[-1]) != int(entry["speaker_id"]):
                return True
            previous_end = match.end()
        return False

    def cue_owners_match() -> bool:
        if cues_by_turn:
            if len(cues_by_turn) != len(source_entries):
                return False
            for cue, entry in zip(cues_by_turn, source_entries):
                if cue is None:
                    continue
                if cue["speaker"].casefold() != str(entry["speaker"]).casefold():
                    return False
                if cue["speaker_id"] and cue["speaker_id"] != int(entry["speaker_id"]):
                    return False
            return True
        if not cues:
            return True
        if len(cues) != len(source_entries):
            return False
        for cue, entry in zip(cues, source_entries):
            if cue["speaker"].casefold() != str(entry["speaker"]).casefold():
                return False
            if cue["speaker_id"] and cue["speaker_id"] != int(entry["speaker_id"]):
                return False
        return True

    if not cue_owners_match():
        return result

    if tag_matches:
        if len(tag_matches) != len(source_entries):
            return result
        for entry, match in zip(source_entries, tag_matches):
            if (
                _canonical_h3_language_tag(match.group(1) or "")
                != _canonical_h3_language_tag(entry.get("language") or "")
                or (match.group(2) or "").strip() != str(entry["words"]).strip()
            ):
                return result
        if explicit_ids_conflict(tag_matches):
            return result

        updated = body
        insertions = []
        for index, (entry, match) in enumerate(zip(source_entries, tag_matches)):
            prefix = body[max(0, match.start() - 100):match.start()]
            canonical = re.search(
                rf"{re.escape(str(entry['speaker']))}\s+\(S{int(entry['speaker_id'])}\)\s+"
                rf"(?:says?|speaks?|asks?|replies?|answers?)\s*[:,—-]?\s*$",
                prefix, flags=re.IGNORECASE,
            )
            if not canonical:
                if cues:
                    # A complete, explicitly named cue sequence already proves
                    # ownership. Add only its missing stable ID rather than
                    # repeating the name and speech verb.
                    insertions.append((match.start(), f"(S{int(entry['speaker_id'])}) "))
                else:
                    insertions.append((match.start(),
                        f"{entry['speaker']} (S{int(entry['speaker_id'])}) says, "))
        for position, text in reversed(insertions):
            updated = updated[:position] + text + updated[position:]
    else:
        # With no native tags, compile only complete, ordered, explicitly
        # named speech cues. The cue itself is replaced in place; surrounding
        # action, reactions, and shot prose remain in their original order.
        if not cues or len(cues) != len(source_entries):
            return result
        # Subject-bound clauses establish ownership but also contain visual
        # action. Wait for the writer to supply the native tag instead of
        # replacing that entire clause with a dialogue marker.
        if any(cue.get("subject_bound") for cue in cues):
            return result
        if any(cue["speaker_id"] and cue["speaker_id"] != int(entry["speaker_id"])
               for cue, entry in zip(cues, source_entries)):
            return result
        updated = body
        for cue, entry in reversed(list(zip(cues, source_entries))):
            compiled = (
                f"{entry['speaker']} (S{int(entry['speaker_id'])}) says, "
                f"<d>[{entry['language']}] {entry['words']}</d>"
            )
            updated = updated[:cue["start"]] + compiled + updated[cue["end"]:]

    return str(result[:body_match.start(1)] + updated + result[body_match.end(1):])


_H3_VISUAL_CATEGORY_PATTERNS = (
    r"\b(?:camera|shot|frame|framing|foreground|midground|background|screen[- ](?:left|right)|"
    r"close[- ]?up|medium[- ]?shot|wide[- ]?shot|angle|lens|composition)\b",
    r"\b(?:woman|man|person|people|child|face|hair|eyes?|build|silhouette|subject|character)\b",
    r"\b(?:wearing|dressed|wardrobe|shirt|jacket|coat|dress|suit|trousers|pants|skirt|shoes?|hat)\b",
    r"\b(?:interior|exterior|room|street|kitchen|office|building|wall|window|door|furniture|"
    r"table|desk|landscape|environment|setting)\b",
    r"\b(?:light|lighting|lit|shadow|sunlight|neon|warm|cool|bright|dim|color|palette|contrast)\b",
)


def _h3_visual_category_count(text: str) -> int:
    import re
    return sum(
        1 for pattern in _H3_VISUAL_CATEGORY_PATTERNS
        if re.search(pattern, str(text or ""), flags=re.IGNORECASE)
    )


def _h3_visual_grounding_contract_satisfied(prompt: str, result: str) -> bool:
    """Reject H3 start-frame rewrites that merely repackage user prose."""

    import re
    match = re.search(
        r"(?ms)^\s*integrated_multimodal_description\s*:(.*?)"
        r"(?=^\s*overall_soundscape\s*:)",
        str(result or ""),
    )
    if not match:
        return False
    description = match.group(1)
    category_count = _h3_visual_category_count(description)
    if category_count < 3:
        return False

    source_words = {
        word for word in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}", str(prompt or "").casefold())
    }
    description_words = {
        word for word in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}", description.casefold())
    }
    novel_words = description_words - source_words - {
        "shot", "video", "seconds", "target", "picture", "requested",
        "scene", "shows", "visible", "camera", "final", "frame",
    }
    # A user's already-rich prompt needs less invention; otherwise require
    # enough genuinely new visual vocabulary to show that the image was used.
    return len(novel_words) >= 8 or _h3_visual_category_count(prompt) >= 3


def _inject_h3_visual_anchor(result: str, anchor: str) -> str:
    """Insert a compact observed-frame description into the H3 visual field."""

    import re
    anchor = repair_text(anchor)
    # A vision-only repair is never allowed to introduce extra speech.
    anchor = re.sub(r"(?is)<\s*d\s*>.*?<\s*/\s*d\s*>", "", anchor)
    anchor = re.sub(r"(?is)<\s*/?\s*d\s*>", "", anchor)
    anchor = re.sub(r"(?m)^\s*(?:#{1,4}\s*)?(?:visual anchor|description)\s*:\s*", "", anchor)
    anchor = " ".join(anchor.replace("**", "").split()).strip()
    if not anchor or _h3_visual_category_count(anchor) < 3:
        return result
    anchor = anchor[:1800].rstrip()

    match = re.search(
        r"(?mi)^\s*integrated_multimodal_description\s*:\s*",
        str(result or ""),
    )
    if not match:
        return result
    insert_at = match.end()
    remainder = result[insert_at:]
    shot = re.match(r"\[Shot\s+1\]\s*", remainder, flags=re.IGNORECASE)
    if shot:
        insert_at += shot.end()
    prefix = "Attached-frame visual evidence in supplied timeline order: "
    return result[:insert_at] + prefix + anchor + ". " + result[insert_at:]


def _ensure_h3_visual_grounding(
    result: str,
    prompt: str,
    image_paths: Optional[list],
    *,
    generate_fn,
) -> str:
    """Run one focused vision pass when the main H3 rewrite ignored images."""

    if not image_paths or _h3_visual_grounding_contract_satisfied(prompt, result):
        return result
    print("[Enhance] H3 rewrite lacked concrete frame evidence; grounding from attached image(s).")
    try:
        anchor = generate_fn(
            prompt=(
                f"There are {len(image_paths)} attached target-frame image(s), in order. "
                "Describe only concrete visible facts needed to preserve them in a generated video. "
                f"The separate action request is: {prompt}"
            ),
            system_prompt=(
                "Act as a visual continuity observer. Return one compact factual paragraph. "
                "For every attached image, describe visible subject count and appearance, wardrobe, "
                "screen position and composition, setting and important objects, lighting and color, "
                "and camera framing. Do not invent identity, dialogue, action, emotion, or unseen facts. "
                "Do not output markdown, field labels, quotation marks, or model instructions."
            ),
            max_new_tokens=max(240, min(700, len(image_paths) * 220)),
            temperature=0.15,
            image_paths=image_paths,
            enable_thinking=False,
            thinking_budget=2048,
            frequency_penalty=0.2,
            presence_penalty=0.0,
        )
    except Exception as exc:
        print(f"[Enhance] Focused H3 visual grounding was unavailable: {exc}")
        return result
    grounded = _inject_h3_visual_anchor(result, repair_text(anchor))
    if grounded == result:
        print("[Enhance] Focused H3 visual pass returned no usable grounding details.")
    return grounded


def validate_h3_source_dialogue_duration(prompt: str, duration_seconds: Optional[float]) -> None:
    """Reject impossible exact scripts before asking the writer to preserve them."""
    import math
    import re
    from services.dialogue_timing import DIALOGUE_DEFAULT_WORDS_PER_SECOND, DIALOGUE_MAX_WORDS_PER_SECOND
    from services.dialogue_writing import spoken_word_count
    from services.h3_prompt_budget import H3PromptBudgetError
    from services.h3_dialogue_source import unclosed_h3_spoken_quote_error

    prompt = normalize_h3_dialogue_tags(prompt)
    inside_dialogue = False
    for tag in re.finditer(r"</?d>", prompt, flags=re.IGNORECASE):
        opening = tag.group().lower() == "<d>"
        if opening == inside_dialogue:
            raise H3PromptBudgetError(
                "MiniMax H3 found an unclosed or nested dialogue tag. Use <d>spoken words</d> "
                "for each line, with stage and sound directions outside the tags. "
                "Your original prompt has not been changed."
            )
        inside_dialogue = opening
    if inside_dialogue:
        raise H3PromptBudgetError(
            "MiniMax H3 found an unclosed dialogue tag. Close the spoken line with </d> "
            "before enhancing. Your original prompt has not been changed."
        )
    source_error = unclosed_h3_spoken_quote_error(prompt)
    if source_error:
        raise H3PromptBudgetError(source_error)
    if duration_seconds is None or float(duration_seconds) <= 0:
        return
    duration = float(duration_seconds)
    count = sum(spoken_word_count(line) for line in _extract_h3_quoted_dialogue(prompt))
    maximum = math.floor(duration * DIALOGUE_MAX_WORDS_PER_SECOND)
    if count > maximum:
        recommended = math.ceil(count / DIALOGUE_DEFAULT_WORDS_PER_SECOND)
        raise H3PromptBudgetError(
            f"The supplied dialogue has {count} spoken words, but the selected {duration:.1f} seconds "
            f"can fit at most {maximum}. Increase the duration to at least {recommended} seconds "
            "or add another window, leaving extra time for reactions and action, or shorten the dialogue. "
            "Your original lines have not been changed."
        )


def _h3_speech_timing_satisfied(prompt, result, duration_seconds, planning_style="faithful") -> bool:
    if planning_style != "adaptive":
        blocks = _extract_h3_dialogue_blocks(result)
        if not _h3_requests_speech(prompt):
            return not blocks
        if not blocks:
            return False
        from services.dialogue_writing import spoken_word_count

        word_limit = float(duration_seconds or 8) * 3
        if sum(spoken_word_count(line) for line in blocks) > word_limit:
            return False
        source_timing = _h3_explicit_source_dialogue_timing(prompt)
        if source_timing is None:
            # Untimed exact dialogue still needs native H3 blocks and a real
            # speech budget, but it does not need invented silent intervals.
            return True
        return _h3_source_timing_contract_satisfied(source_timing, result)
    from services.adaptive_enhancement import adaptive_dialogue_expected
    from services.dialogue_writing import spoken_word_count
    blocks = _extract_h3_dialogue_blocks(result)
    if not adaptive_dialogue_expected(prompt):
        return not blocks
    # Native dialogue blocks and a real speech budget are the constraints.
    # A valid natural conversation need not repeat a particular "from 0 to"
    # phrase or prohibit breathing to pass a string-based fidelity check.
    return sum(spoken_word_count(line) for line in blocks) <= float(duration_seconds or 8) * 3


def _h3_timing_cue_present(text: str) -> bool:
    import re

    return bool(re.search(
        r"(?i)\b(?:dialogue|speech|spoken\s+line|speak\w*|talk\w*|say|says|said|"
        r"ask|asks|asked|reply|replies|replied|answer|answers|answered|"
        r"voice|voices|vocal|silent|silence|quiet|mouths?)\b|<d\b",
        str(text or ""),
    ))


def _h3_mask_spoken_timing_text(text: str) -> str:
    import re

    def mask_words(match) -> str:
        return re.sub(r"[^.!?;\r\n]", " ", match.group(0))

    value = re.sub(r"(?is)<d\b[^>]*>.*?</d\s*>", " <d> ", str(text or ""))
    return re.sub(r'"[^"\r\n]*"|“[^”\r\n]*”|‘[^’\r\n]*’', mask_words, value)


def _h3_timing_quiet_cue_present(text: str) -> bool:
    import re

    return bool(re.search(
        r"(?i)\b(?:silent|silence|quiet|no\s+(?:human\s+)?(?:voices?|speech|dialogue)|"
        r"no\s+(?:one|body)\s+(?:speaks?|talks?)|without\s+(?:human\s+)?"
        r"(?:voices?|speech)|mouths?\s+(?:stay\s+|remain\s+|are\s+)?closed)\b",
        _h3_mask_spoken_timing_text(text),
    ))


def _h3_timing_closed_mouths_required(text: str) -> bool:
    import re

    return bool(re.search(
        r"(?i)\bmouths?\s+(?:stay\s+|remain\s+|are\s+)?closed\b",
        _h3_mask_spoken_timing_text(text),
    ))


def _h3_timing_range_values(
    text: str,
    *,
    require_timing_cue: bool,
) -> list[tuple[float, float, int, int, bool, bool]]:
    """Read explicit numeric intervals without confusing duration labels for maps."""
    import re

    value = str(text or "")
    # A spoken line may itself mention times. Do not promote those words into
    # instructions about the source timeline.
    if require_timing_cue:
        value = _h3_mask_spoken_timing_text(value)

    number = r"(?:\d{1,2}:)?\d+(?:\.\d+)?"
    interval_re = re.compile(
        rf"(?i)(?P<start>{number})\s*(?P<start_unit>seconds?|secs?|s)?\s*"
        rf"(?:to|through|until|[-–—])\s*(?P<end>{number})\s*"
        rf"(?P<end_unit>seconds?|secs?|s)?\b"
    )
    point_re = re.compile(
        rf"(?i)\b(?:at|by|after|before|until|around|approximately|approx\.)\s+"
        rf"(?P<point>{number})\s*(?P<unit>seconds?|secs?|s)\b"
    )

    def seconds(raw: str) -> float:
        if ":" in raw:
            minutes, remainder = raw.rsplit(":", 1)
            return float(minutes) * 60 + float(remainder)
        return float(raw)

    rows: list[tuple[float, float, int, int, bool, bool]] = []
    interval_spans: list[tuple[int, int]] = []
    interval_matches = list(interval_re.finditer(value))
    for index, match in enumerate(interval_matches):
        start_raw, end_raw = match.group("start"), match.group("end")
        # Bare number pairs are too ambiguous; require units or clock notation.
        if not (match.group("start_unit") or match.group("end_unit") or ":" in start_raw or ":" in end_raw):
            continue
        context_start = max(
            value.rfind(marker, max(0, match.start() - 220), match.start())
            for marker in (".", "!", "?", "\n", "\r")
        ) + 1
        context_end_candidates = [
            position for marker in (".", "!", "?", "\n", "\r")
            if (position := value.find(marker, match.end(), min(len(value), match.end() + 220))) >= 0
        ]
        context_end = min(context_end_candidates) if context_end_candidates else min(len(value), match.end() + 220)
        if index:
            context_start = max(context_start, interval_matches[index - 1].end())
        if index + 1 < len(interval_matches):
            context_end = min(context_end, interval_matches[index + 1].start())
        context = value[context_start:context_end]
        if require_timing_cue and not _h3_timing_cue_present(context):
            continue
        rows.append((
            seconds(start_raw), seconds(end_raw), match.start(), match.end(),
            _h3_timing_quiet_cue_present(context),
            _h3_timing_closed_mouths_required(context),
        ))
        interval_spans.append((match.start(), match.end()))
    for match in point_re.finditer(value):
        if any(start <= match.start() and match.end() <= end for start, end in interval_spans):
            continue
        context_start = max(
            value.rfind(marker, max(0, match.start() - 220), match.start())
            for marker in (".", "!", "?", "\n", "\r")
        ) + 1
        context_end_candidates = [
            position for marker in (".", "!", "?", "\n", "\r")
            if (position := value.find(marker, match.end(), min(len(value), match.end() + 220))) >= 0
        ]
        context_end = min(context_end_candidates) if context_end_candidates else min(len(value), match.end() + 220)
        previous_intervals = [finish for begin, finish in interval_spans if finish <= match.start()]
        next_intervals = [begin for begin, finish in interval_spans if begin >= match.end()]
        if previous_intervals:
            context_start = max(context_start, max(previous_intervals))
        if next_intervals:
            context_end = min(context_end, min(next_intervals))
        context = value[context_start:context_end]
        if require_timing_cue and not _h3_timing_cue_present(context):
            continue
        point = seconds(match.group("point"))
        rows.append((
            point, point, match.start(), match.end(),
            _h3_timing_quiet_cue_present(context),
            _h3_timing_closed_mouths_required(context),
        ))
    return rows


def _h3_explicit_source_dialogue_timing(prompt: str) -> Optional[list[tuple[float, float, bool, bool]]]:
    """Return source-authored H3 speech/quiet ranges, excluding duration labels."""
    from services.h3_authored_brief import authored_timed_brief

    source = str(prompt or "")
    if not _h3_requests_speech(source):
        return None

    # Reuse the storyboard parser for its strict, contiguous authored maps.
    timed_events = authored_timed_brief(source).get("events", [])
    if timed_events:
        return [
            (
                float(event["source_start_seconds"]),
                float(event["source_end_seconds"]),
                _h3_timing_quiet_cue_present(event.get("text", "")),
                _h3_timing_closed_mouths_required(event.get("text", "")),
            )
            for event in timed_events
        ]

    intervals = _h3_timing_range_values(source, require_timing_cue=True)
    if not intervals:
        return None
    # Multiple cue forms may point at the same boundary (for example,
    # “from 0 until 2 seconds”). Collapse duplicate ranges and anchors.
    unique: dict[tuple[float, float], tuple[bool, bool]] = {}
    for start, end, _begin, _finish, quiet, closed_mouths in intervals:
        key = (start, end)
        previous = unique.get(key, (False, False))
        unique[key] = (
            previous[0] or quiet,
            previous[1] or closed_mouths,
        )
    return [
        (start, end, quiet, closed_mouths)
        for (start, end), (quiet, closed_mouths) in unique.items()
    ]


def _h3_source_timing_contract_satisfied(
    source_timing: list[tuple[float, float, bool, bool]],
    result: str,
) -> bool:
    """Keep explicit source intervals and any requested quiet state in the draft."""
    actual = _h3_timing_range_values(result, require_timing_cue=False)
    for source_start, source_end, quiet, closed_mouths in source_timing:
        match = None
        for start, end, begin, finish, _actual_quiet, _actual_closed_mouths in actual:
            if source_start == source_end:
                same_point = abs(start - source_start) <= 0.05 and abs(end - source_end) <= 0.05
                is_boundary = abs(start - source_start) <= 0.05 or abs(end - source_start) <= 0.05
                if same_point or is_boundary:
                    match = (begin, finish)
                    break
            elif abs(start - source_start) <= 0.05 and abs(end - source_end) <= 0.05:
                match = (begin, finish)
                break
        if match is None:
            return False
        context = _h3_timing_interval_context(result, match[0], match[1], actual)
        if quiet:
            if not _h3_timing_quiet_cue_present(context):
                return False
        if closed_mouths:
            if not _h3_timing_closed_mouths_required(context):
                return False
    return True


def _h3_timing_interval_context(
    text: str,
    start: int,
    end: int,
    intervals: list[tuple[float, float, int, int, bool, bool]],
) -> str:
    """Return only the sentence/clause owning a matched interval."""
    value = str(text or "")
    boundaries = (".", "!", "?", "\n", "\r")
    previous_boundary = max(
        value.rfind(marker, 0, start) for marker in boundaries
    )
    next_boundaries = [
        position for marker in boundaries
        if (position := value.find(marker, end)) >= 0
    ]
    context_start = previous_boundary + 1
    context_end = min(next_boundaries) if next_boundaries else len(value)

    # Adjacent timestamped clauses are sometimes written without punctuation.
    previous_intervals = [finish for _a, _b, _begin, finish, _q, _m in intervals if finish <= start]
    next_intervals = [begin for _a, _b, begin, _finish, _q, _m in intervals if begin >= end and begin != start]
    if previous_intervals:
        context_start = max(context_start, max(previous_intervals))
    if next_intervals:
        context_end = min(context_end, min(next_intervals))
    return value[context_start:context_end]


def _h3_timed_silence_contract_satisfied(
    prompt: str,
    result: str,
    duration_seconds: Optional[float],
) -> bool:
    """Require explicit non-vocal time allocation around requested speech."""
    if not _h3_requests_speech(prompt):
        return True
    import re
    text = str(result or "")
    has_opening_interval = bool(re.search(r"(?i)\bfrom\s+0(?:\.0+)?\s+(?:to|until)", text))
    has_closed_mouths = bool(re.search(r"(?i)\bmouths?\b.{0,50}\bclosed\b", text))
    has_no_voice = bool(
        re.search(r"(?i)\b(?:no|without)\s+(?:human\s+)?(?:voices?|speech|vocal)", text)
    )
    has_remaining_interval = bool(
        re.search(r"(?i)\bfrom\s+\d+(?:\.\d+)?\s+(?:to|until)\s+\d+(?:\.\d+)?\s+seconds", text)
    )
    return has_opening_interval and has_closed_mouths and has_no_voice and has_remaining_interval


def _h3_ref2va_reference_rows(reference_context: Optional[str]) -> list[tuple[str, str]]:
    """Return each numbered Omni media row once, preserving source order."""
    import re
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, description in re.findall(
        r"(?mi)^\s*(<(?:Picture|Video|Audio)\s+\d+>)\s*:\s*(.*?)\s*$",
        str(reference_context or ""),
    ):
        key = label.casefold()
        if key in seen:
            continue
        seen.add(key)
        rows.append((label, description.strip()))
    return rows


def _h3_ref2va_normalized_name(value: str) -> str:
    import re
    value = re.sub(
        r"(?i)\b(?:voice|visual|identity|appearance|reference|soundtrack)\b",
        " ",
        str(value or ""),
    )
    return " ".join(re.findall(r"[\w'-]+", value.casefold())).strip()


def _parse_h3_ref2va_subject_manifest(
    reference_context: Optional[str],
) -> list[dict]:
    """Compile the ordered Omni inventory into immutable Subject bindings.

    The browser emits an explicit saved-character contract.  Older saved runs
    used a generic ``<Subject N>`` placeholder, so this parser also upgrades
    those rows and can infer a conservative mapping from ordinary media rows.
    """
    import re

    source = str(reference_context or "")
    rows = _h3_ref2va_reference_rows(source)
    subjects: dict[int, dict] = {}
    claimed: set[str] = set()
    object_pictures = {
        label.casefold() for label, description in rows
        if label.startswith("<Picture") and re.search(
            r"(?i)\b(?:intent\s*=\s*OBJECT REFERENCE|image_intent\s*=\s*object)(?=\s*(?:;|$))",
            description,
        )
    }
    object_pictures.update(label.casefold() for label in re.findall(
        r"(?mi)^\s*(<Picture\s+\d+>)\s+is\s+an\s+object\s*/\s*prop\s+reference\b",
        source,
    ))

    def ensure(index: int, name: str = "") -> dict:
        item = subjects.setdefault(index, {
            "index": index,
            "name": name.strip() or f"requested subject {index}",
            "pictures": [],
            "videos": [],
            "audios": [],
        })
        if name.strip() and str(item.get("name", "")).startswith("requested subject"):
            item["name"] = name.strip()
        return item

    def attach(item: dict, label: str) -> None:
        if label.casefold() in object_pictures:
            return
        kind = label[1:].split(None, 1)[0].casefold()
        key = {"picture": "pictures", "video": "videos", "audio": "audios"}.get(kind)
        if key and label not in item[key]:
            item[key].append(label)
            claimed.add(label.casefold())

    exact_pattern = re.compile(
        r'(?mi)^\s*Saved character\s+"([^"]+)"\s+is\s+(?:exactly\s+)?'
        r'<Subject\s+(\d+)>(?:\s+\(S\d+\))?\s*:\s*(.*?)\s*$'
    )
    for name, subject_no, body in exact_pattern.findall(source):
        labels = re.findall(r"<(?:Picture|Video|Audio)\s+\d+>", body)
        if labels and all(label.casefold() in object_pictures for label in labels):
            continue
        item = ensure(int(subject_no), name)
        for label in labels:
            attach(item, label)

    # Queued Enhance uses the native inventory from _reference_context, while
    # Enhance Now sends media rows / Saved character bindings. Both describe
    # the same immutable Subject ordering. Do not discard the queued map.
    for subject_no, name, label in re.findall(
        r"(?m)^<Subject (\d+)> is (.+?) from (<(?:Picture|Video) \d+>), preserving\b",
        source,
    ):
        attach(ensure(int(subject_no), name), label)
    for label, subject_no in re.findall(
        r"(?m)^(<Audio \d+>) is the voice-timbre reference for <Subject (\d+)>", source,
    ):
        if int(subject_no) in subjects:
            attach(subjects[int(subject_no)], label)

    # Compatibility with pre-v2 saved-character context. Assign one Subject
    # per saved character instead of preserving the literal N placeholder.
    old_pattern = re.compile(
        r'(?mi)^\s*Saved character\s+"([^"]+)"\s*:\s*(.*?)\s+'
        r'all define one stable <Subject\s+N>.*$'
    )
    next_index = max(subjects, default=0) + 1
    for name, body in old_pattern.findall(source):
        labels = re.findall(r"<(?:Picture|Video|Audio)\s+\d+>", body)
        if labels and all(label.casefold() in claimed or label.casefold() in object_pictures for label in labels):
            continue
        item = ensure(next_index, name)
        next_index += 1
        for label in labels:
            attach(item, label)

    # Add visual identities that were not part of a saved-character row.
    # Native inventories also emit retention rows for motion, scene, style,
    # and composition references. Those rows must not invent character
    # Subjects merely because their label is a Picture or Video.
    for label, description in rows:
        if label.casefold() in claimed or label.casefold() in object_pictures or not label.startswith(("<Picture", "<Video")):
            continue
        if re.match(
            r"(?i)^(?:partially_preserved|fully_preserved|weak_reference|"
            r"partially_copy|fully_copy|retention\s*=\s*(?:reference|"
            r"partial(?:ly)?[_ -]?preserved|full(?:y)?[_ -]?preserved|"
            r"weak[_ -]?reference|partial|full|copy))\b",
            description,
        ):
            continue
        intent_match = re.search(
            r"(?i)\b(?:image_intent|video_intent|intent)\s*=\s*([^;\r\n]+)",
            description,
        )
        if intent_match:
            intent = re.sub(r"[_-]+", " ", intent_match.group(1)).strip().casefold()
            if label.startswith("<Video") and not re.search(r"\b(?:character|identity)\b", intent):
                continue
            if label.startswith("<Picture") and re.search(
                r"\b(?:object|prop|composition|blocking|scene|style|motion)\b", intent,
            ):
                continue
        elif label.startswith("<Video") and re.search(
            r"(?i)\b(?:motion|camera|framing|composition|scene|environment|timing)\b",
            description,
        ):
            continue
        name_match = re.search(
            r"(?i)(?:reference|evidence)\s+for\s+([^;]+)", description
        )
        name = (name_match.group(1) if name_match else "").strip()
        normalized = _h3_ref2va_normalized_name(name)
        existing = next((
            item for item in subjects.values()
            if normalized and _h3_ref2va_normalized_name(item.get("name", "")) == normalized
        ), None)
        if existing is None:
            existing = ensure(next_index, name or f"requested subject {next_index}")
            next_index += 1
        attach(existing, label)

    def is_voice_reference(description: str) -> bool:
        # The selected role is authoritative even when a music file's name
        # contains "voice". Only legacy inventories need prose inference.
        intent = re.search(r"(?i)\bintent\s*=\s*([^;\r\n]+)", description)
        if intent:
            return intent.group(1).strip().casefold() == "voice reference"
        return bool(re.search(r"(?i)\bvoice(?:-|\s)?timbre\b|\bvoice\b", description))

    voice_rows = [
        (label, description)
        for label, description in rows
        if label.startswith("<Audio")
        and is_voice_reference(description)
    ]
    unbound_voice_position = 0
    ordered_subjects = lambda: [subjects[index] for index in sorted(subjects)]
    for label, description in voice_rows:
        if label.casefold() in claimed:
            continue
        voice_name = description.split(";", 1)[0].strip()
        normalized_voice = _h3_ref2va_normalized_name(voice_name)
        match = next((
            item for item in ordered_subjects()
            if normalized_voice
            and (
                _h3_ref2va_normalized_name(item.get("name", "")) in normalized_voice
                or normalized_voice in _h3_ref2va_normalized_name(item.get("name", ""))
            )
        ), None)
        if match is None and subjects:
            match = ordered_subjects()[min(unbound_voice_position, len(subjects) - 1)]
            unbound_voice_position += 1
        if match is None:
            match = ensure(next_index, voice_name or f"requested subject {next_index}")
            next_index += 1
        attach(match, label)

    # Preserve deterministic numbering but remove accidental empty subjects.
    return [
        subjects[index]
        for index in sorted(subjects)
        if any(subjects[index][key] for key in ("pictures", "videos", "audios"))
    ]


def _canonical_h3_ref2va_subject_fields(
    reference_context: Optional[str],
    subject_speaker_ids: Optional[dict[int, int]] = None,
) -> tuple[str, str]:
    """Build authoritative subject_definitions and retention_analysis text."""
    manifest = _parse_h3_ref2va_subject_manifest(reference_context)
    rows = _h3_ref2va_reference_rows(reference_context)
    definitions: list[str] = []
    retention: list[str] = []
    claimed: set[str] = set()
    subject_speaker_ids = dict(subject_speaker_ids or {})
    # These fields are already generated from typed reference roles by the
    # server. Keep scene/style/composition/music roles as well as identities;
    # only add the independent first-vocal-event IDs for speaking characters.
    import re
    native_definitions = [line for line in str(reference_context or "").splitlines() if re.match(
        r"<(?:Subject|Picture|Video|Audio) \d+> (?:is|provides|supplies)\b|"
        r"The exact target soundtrack supplies\b", line,
    )]
    if native_definitions:
        def bind_speaker(match):
            speaker = subject_speaker_ids.get(int(match.group(1)))
            return match.group(0) + (f" (S{speaker})" if speaker is not None else "")
        definitions = re.sub(r"<Subject (\d+)>", bind_speaker, " ".join(native_definitions))
        retention = [line for line in str(reference_context or "").splitlines() if re.match(
            r"(?:<(?:Subject|Picture|Video|Audio) \d+>|Exact target soundtrack):\s*", line,
        )]
        return definitions, " ".join(retention) or "Preserve the supplied reference roles."
    for subject in manifest:
        index = int(subject["index"])
        name = str(subject.get("name") or f"requested subject {index}")
        speaker_id = subject_speaker_ids.get(index)
        speaker_suffix = f" (S{speaker_id})" if speaker_id is not None else ""
        parts = [f'<Subject {index}>{speaker_suffix} is the stable character "{name}".']
        for label in subject["pictures"]:
            parts.append(
                f"{label} defines this Subject's identity and appearance only; reject its "
                "source background, framing, composition, pose, and opening frame."
            )
            claimed.add(label.casefold())
        for label in subject["videos"]:
            parts.append(
                f"{label} defines this Subject's identity, appearance, and characteristic motion "
                "only; reject its source setting, camera, edit rhythm, action, and opening frame."
            )
            claimed.add(label.casefold())
        for label in subject["audios"]:
            parts.append(
                f"{label} is the voice-timbre reference for <Subject {index}>{speaker_suffix}; use "
                "only vocal identity, timbre, emotion, and delivery without copying source words, "
                "waveform, timing, source room tone, reverberation, echo, background noise, microphone "
                "coloration, or spatial acoustics. Render the new performance acoustically inside the "
                "target environment."
            )
            claimed.add(label.casefold())
        definitions.append(" ".join(parts))
        retention.append(
            f"<Subject {index}> (appears in [Shot 1]): fully_preserved - preserve the stable "
            f"identity and appearance of {name}."
        )

    for label, description in rows:
        if label.casefold() in claimed:
            if label.startswith("<Audio"):
                retention.append(
                    f"{label}: reference - preserve voice timbre, emotion, and delivery only; "
                    "reject source recording-room acoustics."
                )
            elif label.startswith("<Video"):
                retention.append(
                    f"{label}: partially_preserved - retain the mapped character evidence only."
                )
            else:
                retention.append(
                    f"{label}: fully_preserved - retain mapped identity and appearance only."
                )
            continue
        if label.startswith("<Audio"):
            if re.search(r"(?i)\bintent\s*=\s*SOUND EFFECT REFERENCE\b", description):
                definitions.append(
                    f"{label} is a reusable sound-effect reference; generate matching "
                    "effects for the requested actions using its timbre and texture, "
                    "with timing determined by those actions in each window."
                )
                retention.append(
                    f"{label}: reference - retain the sound effect's timbre and "
                    "texture without copying its waveform or original timing."
                )
                continue
            marker = "fully_copy" if "AUDIO REUSE" in description.upper() else "weak_reference"
        elif label.startswith("<Picture") and re.search(
            r"(?i)\b(?:intent\s*=\s*OBJECT REFERENCE|image_intent\s*=\s*object)(?=\s*(?:;|$))",
            description,
        ):
            from models.minimax_h3.reference_manifest import object_reference_prompt_contract

            name_match = re.search(r"(?i)reference\s+for\s+([^;]+)", description)
            role = name_match.group(1) if name_match else description.split(";", 1)[0]
            definition, analysis = object_reference_prompt_contract(label, role)
            definitions.append(definition)
            retention.append(analysis)
            continue
        elif label.startswith("<Video"):
            marker = "partially_preserved"
        else:
            marker = "weak_reference"
        retention.append(f"{label}: {marker} - follow its ordered reference role.")

    return (
        " ".join(definitions) or "Use the supplied ordered references according to their roles.",
        " ".join(retention) or "Preserve the supplied reference roles according to the ordered media map.",
    )


def _replace_h3_structured_field(
    result: str,
    field: str,
    next_field: str,
    value: str,
) -> str:
    import re
    pattern = re.compile(
        rf"(?ms)(^\s*{re.escape(field)}\s*:).*?(?=^\s*{re.escape(next_field)}\s*:)",
    )
    if not pattern.search(str(result or "")):
        return result
    return pattern.sub(lambda match: f"{match.group(1)} {value}\n", result, count=1)


def _canonicalize_h3_ref2va_reference_fields(
    result: str,
    reference_context: Optional[str],
    prompt: Optional[str] = None,
) -> str:
    import re
    from models.minimax_h3.speakers import H3SpeakerBindingError

    if reference_context and not re.search(r"<(?:Subject|Picture|Video|Audio)\s+\d+>", reference_context, re.I):
        # With no attached media, the writer owns prompt-native character
        # descriptions. Do not replace them with an empty reference template.
        return _replace_h3_structured_field(
            result, "retention_analysis", "detailed_description", "N/A — no reference media."
        )
    dialogue_source = str(prompt or "")
    source_has_dialogue = bool(_extract_h3_source_dialogue_entries(dialogue_source, reference_context))
    if not source_has_dialogue:
        detail_match = re.search(
            r"(?ms)^\s*detailed_description\s*:(.*?)(?=^\s*overall_soundscape\s*:)",
            str(result or ""),
        )
        dialogue_source = detail_match.group(1) if detail_match else str(result or "")
    try:
        speaker_map = ({} if has_h3_performance_audio(reference_context) else
                       _h3_ref2va_subject_speaker_map(dialogue_source, reference_context))
    except H3SpeakerBindingError:
        if source_has_dialogue:
            raise
        # Invalid AI-authored ownership must reach the existing validation /
        # retry path, not abort enhancement after an otherwise successful LLM
        # response. Keep the draft intact for the binding validator to reject.
        speaker_map = {}
    definitions, retention = _canonical_h3_ref2va_subject_fields(
        reference_context,
        speaker_map,
    )
    result = _replace_h3_structured_field(
        result, "subject_definitions", "summary", definitions
    )
    return _replace_h3_structured_field(
        result, "retention_analysis", "detailed_description", retention
    )


def _canonicalize_h3_ref2va_dialogue_speakers(
    result: str,
    prompt: str,
    reference_context: Optional[str],
) -> str:
    """Repair exact user dialogue to the speaker bound by the reference map."""
    if has_h3_performance_audio(reference_context):
        return result
    import re
    text = str(result or "")
    cursor = 0
    manifest = {int(subject['index']): subject
                for subject in _parse_h3_ref2va_subject_manifest(reference_context)}
    for entry in _extract_h3_source_dialogue_entries(prompt, reference_context):
        speaker_id = entry.get("speaker_id")
        if not speaker_id:
            continue
        source_words = entry["words"]
        spoken_words = source_words.rstrip(".!?") or source_words
        # Writers often normalize curly apostrophes or supply end punctuation.
        # Recognize that presentation change, then restore the literal quote.
        words_pattern = re.sub(r"['’‘]", "['’‘]", _h3_dialogue_words_pattern(spoken_words))
        match = re.compile(
            rf"(?P<opening><d>\s*\[[^\]]+\]\s*){words_pattern}[.!?]*\s*</d>",
            flags=re.DOTALL | re.IGNORECASE,
        ).search(text, cursor)
        if not match:
            continue
        prefix_start = max(cursor, match.start() - 180)
        prefix = text[prefix_start:match.start()]
        subject_id = entry.get("subject_id")
        binding = (
            f"<Subject {subject_id}> (S{speaker_id})"
            if subject_id is not None else f"(S{speaker_id})"
        )
        ids = list(re.finditer(r"(?:<Subject\s+\d+>\s*)?\(S\d+\)", prefix, flags=re.IGNORECASE))
        if ids:
            last = ids[-1]
            prefix = prefix[:last.start()] + binding + prefix[last.end():]
        else:
            prefix += binding + " "
        if reference_context is not None:
            # The writer may copy an example's voice reference even when the
            # user attached only pictures. The actual speaker's voice binding
            # is known application data; fix that clause without rewriting
            # the words or accepting unrelated invented media elsewhere.
            audios = manifest.get(subject_id, {}).get('audios') or []
            voice = (f"in the voice referenced from {audios[0]}" if audios
                     else "in their own natural voice")
            prefix = re.sub(
                r"\bin\s+(?:the\s+)?voice(?:[- ]timbre)?\s+"
                r"(?:referenced\s+from|from|of)\s+<Audio\s+\d+>",
                lambda _match: voice, prefix, flags=re.I,
            )
        block = f"{match.group('opening')}{source_words}</d>"
        text = text[:prefix_start] + prefix + block + text[match.end():]
        cursor = prefix_start + len(prefix) + len(block)
    if _extract_h3_dialogue_blocks(text) and not re.search(
        r"(?i)no other (?:subject|character).{0,80}(?:repeat|echo|mouth|paraphrase)",
        text,
    ):
        ownership = (
            "Each tagged dialogue block is spoken exactly once by its adjacent mapped speaker only. "
            "No other character repeats, echoes, mouths, or paraphrases another character's line; "
            "while one character speaks, every other visible mouth remains closed."
        )
        soundscape = re.search(r"(?mi)^\s*overall_soundscape\s*:", text)
        insert_at = soundscape.start() if soundscape else len(text)
        text = f"{text[:insert_at].rstrip()} {ownership}\n{text[insert_at:].lstrip()}"

    has_voice_reference = any(
        subject.get("audios")
        for subject in _parse_h3_ref2va_subject_manifest(reference_context)
    )
    if has_voice_reference and not re.search(
        r"(?i)reject.{0,100}source room tone",
        text,
    ):
        acoustics = (
            "Voice references supply vocal identity, timbre, emotion, and delivery only. "
            "Reject source room tone, reverberation, echo, background noise, microphone coloration, "
            "and spatial acoustics; render each new voice with the distance, reflections, and ambience "
            "of the target environment."
        )
        music = re.search(r"(?mi)^\s*non_diegetic_music\s*:", text)
        insert_at = music.start() if music else len(text)
        text = f"{text[:insert_at].rstrip()} {acoustics}\n{text[insert_at:].lstrip()}"
    return text


def _h3_ref2va_reference_contract_issues(
    result: str,
    reference_context: Optional[str],
) -> list[str]:
    """Explain missing, invented, and ambiguous Omni reference bindings."""
    import re
    manifest = _parse_h3_ref2va_subject_manifest(reference_context)
    text = str(result or "")
    issues: list[str] = []

    def add(message: str) -> None:
        if message not in issues:
            issues.append(message)

    if reference_context is not None:
        label_pattern = r"<(?:Subject|Picture|Video|Audio)\s+\d+>"
        supplied_labels = {
            label.casefold()
            for label in re.findall(label_pattern, reference_context, re.I)
        }
        # Legacy inventories can name a saved character on its Picture row;
        # the canonical manifest assigns that character a Subject slot.
        supplied_labels.update(f"<subject {subject['index']}>" for subject in manifest)
        actual_label_values = {
            label.casefold(): label for label in re.findall(label_pattern, text, re.I)
        }
        invented_labels = sorted(
            actual_label_values[key] for key in actual_label_values.keys() - supplied_labels
        )
        if invented_labels:
            add("invented reference label(s): " + ", ".join(invented_labels))

    if re.search(r"<Subject\s+N>", text, flags=re.IGNORECASE):
        add("unresolved placeholder reference <Subject N>")

    expected = {int(subject["index"]) for subject in manifest}
    # Native queued inventories also number environment/style Subjects. They
    # are valid roles, but a retention row alone must not create a character.
    native_role_subjects = {
        int(value)
        for value in re.findall(
            r"(?m)^<Subject (\d+)> is (?:the environment and location|the visual treatment)\b",
            str(reference_context or ""),
        )
    }
    expected.update(native_role_subjects)
    actual_subjects = {
        int(value)
        for value in re.findall(r"<Subject\s+(\d+)>", text, flags=re.IGNORECASE)
    }
    missing_subjects = sorted(expected - actual_subjects)
    if missing_subjects:
        add("missing reference Subject(s): " + ", ".join(
            f"<Subject {value}>" for value in missing_subjects
        ))
    invented_subjects = sorted(actual_subjects - expected)
    if invented_subjects and reference_context is not None:
        add("invented reference Subject(s): " + ", ".join(
            f"<Subject {value}>" for value in invented_subjects
        ))

    # Duplicate ownership in the supplied map is ambiguous before the draft
    # is considered; surface it instead of silently accepting either owner.
    label_owners: dict[str, set[int]] = {}
    for subject in manifest:
        for label in subject["pictures"] + subject["videos"] + subject["audios"]:
            label_owners.setdefault(label.casefold(), set()).add(int(subject["index"]))
    for label, owners in sorted(label_owners.items()):
        if len(owners) > 1:
            add(
                f"ambiguous reference binding {label}: assigned to "
                + ", ".join(f"<Subject {value}>" for value in sorted(owners))
            )

    # Guests may speak without a saved visual reference. Speaker IDs count
    # vocal participants, not referenced Subjects; only their own contiguous,
    # positive event ordering is relevant here.
    actual_speakers = {
        int(value) for value in re.findall(r"\(S(\d+)\)", text, flags=re.IGNORECASE)
    }
    if (manifest or native_role_subjects) and actual_speakers != set(
        range(1, len(actual_speakers) + 1)
    ):
        actual = ", ".join(f"S{value}" for value in sorted(actual_speakers)) or "none"
        add(
            "invalid speaker ID sequence for referenced dialogue: "
            f"found {actual}; expected contiguous IDs from S1"
        )

    # A role-only or empty context need not create a Subject definition block.
    if not expected:
        return issues
    definitions_match = re.search(
        r"(?ms)^\s*subject_definitions\s*:(.*?)(?=^\s*summary\s*:)", text
    )
    if not definitions_match:
        add("missing subject_definitions field for supplied reference Subjects")
        return issues
    definitions = definitions_match.group(1)
    definition_subjects = {
        int(value)
        for value in re.findall(r"<Subject\s+(\d+)>", definitions, re.I)
    }
    for index in sorted(expected - definition_subjects):
        add(f"missing <Subject {index}> definition")
    for subject in manifest:
        index = int(subject["index"])
        for label in subject["pictures"] + subject["videos"] + subject["audios"]:
            if label.casefold() not in definitions.casefold():
                add(f"missing {label} binding from <Subject {index}> definitions")
        for audio_label in subject["audios"]:
            audio_pos = definitions.casefold().find(audio_label.casefold())
            nearby = definitions[max(0, audio_pos - 320):audio_pos + 420]
            if f"<Subject {index}>".casefold() not in nearby.casefold():
                add(f"ambiguous or detached voice reference {audio_label} for <Subject {index}>")
    return issues


def _h3_structured_rejection_reasons(
    result: str,
    *,
    is_h3_ref2va: bool,
    structure_valid: bool,
    dialogue_valid: bool,
    timed_silence_valid: bool,
    reference_issues: list[str],
    dialogue_binding_valid: bool,
) -> list[str]:
    """Build concise, actionable reasons for a rejected structured draft."""
    import re
    reasons: list[str] = []
    fields = _H3_REF2VA_FIELDS if is_h3_ref2va else _H3_CONTEXT_FIELDS
    if not structure_valid:
        structural_reason_count = len(reasons)
        positions = []
        for field in fields:
            matches = list(re.finditer(rf"(?mi)^\s*{re.escape(field)}\s*:", result or ""))
            if not matches:
                reasons.append(f"missing required field {field}:")
            elif len(matches) > 1:
                reasons.append(f"duplicate required field {field}:")
            positions.append(matches[0].start() if matches else None)
        present = [position for position in positions if position is not None]
        if len(present) == len(fields) and present != sorted(present):
            reasons.append("required fields are out of order")
        if len(reasons) == structural_reason_count:
            reasons.append(
                "invalid structured field shape: one or more required field blocks are empty or malformed"
            )
    if not dialogue_valid:
        reasons.append("requested dialogue is missing, changed, or duplicated")
    if not timed_silence_valid:
        reasons.append("required speech timing or nonverbal interval is missing")
    reasons.extend(reference_issues)
    if not dialogue_binding_valid:
        reasons.append("dialogue speaker binding does not match the named reference owner")
    return list(dict.fromkeys(reasons))


def _record_h3_enhancement_rejection(reasons: list[str], *, stage: str) -> None:
    """Attach a rejection explanation to the most recent local writer call."""
    if not reasons:
        return
    from services.enhancement_diagnostics import record_rejection
    record_rejection(reasons, stage=stage)


def _h3_ref2va_reference_contract_satisfied(
    result: str,
    reference_context: Optional[str],
) -> bool:
    """Compatibility boolean wrapper for the explainable reference contract."""
    return not _h3_ref2va_reference_contract_issues(result, reference_context)


def _h3_ref2va_dialogue_binding_contract_satisfied(
    prompt: str,
    result: str,
    reference_context: Optional[str],
) -> bool:
    """Require every explicit line to use its named character's voice ID."""
    import re
    from models.minimax_h3.speakers import H3SpeakerBindingError

    text = str(result or "")
    try:
        # Validate authored lines too, even when the user's request supplied no
        # script. Otherwise an ambiguous AI speaker fails only at generation.
        result_entries = _extract_h3_source_dialogue_entries(text, reference_context)
    except H3SpeakerBindingError:
        return False
    source_entries = _extract_h3_source_dialogue_entries(prompt, reference_context)
    if source_entries:
        from services.dialogue_writing import only_supplied_dialogue_requested

        # Adaptive enhancement adds this explicit closed-script instruction
        # after authoring its turns. When a source closes the script, preserve
        # the full ordered tag sequence; the owner loop below alone would allow
        # extra, duplicated, or reordered guest lines after the required turns.
        if only_supplied_dialogue_requested(prompt) and [
            _h3_dialogue_comparison_text(entry["words"]) for entry in result_entries
        ] != [_h3_dialogue_comparison_text(entry["words"]) for entry in source_entries]:
            return False
    definitions_match = re.search(
        r"(?ms)^\s*subject_definitions\s*:(.*?)(?=^\s*summary\s*:)", text
    )
    definitions = definitions_match.group(1) if definitions_match else ""
    cursor = 0
    result_entry_cursor = 0
    for entry in source_entries:
        speaker_id = entry.get("speaker_id")
        if not speaker_id:
            continue
        words_pattern = _h3_dialogue_words_pattern(entry["words"])
        match = re.compile(
            rf"<d>\s*\[[^\]]+\]\s*{words_pattern}\s*</d>",
            flags=re.DOTALL | re.IGNORECASE,
        ).search(text, cursor)
        if not match:
            return False
        prefix = text[max(cursor, match.start() - 180):match.start()]
        ids = re.findall(r"\(S(\d+)\)", prefix, flags=re.IGNORECASE)
        if not ids or int(ids[-1]) != int(speaker_id):
            return False
        subject_id = entry.get("subject_id")
        # A matching vocal ID and a correct header do not prove that the
        # visible actor beside this particular line is its intended owner.
        # Compare the resolved event too, independently of the S namespace.
        resolved_index = next((
            index for index in range(result_entry_cursor, len(result_entries))
            if _h3_dialogue_comparison_text(result_entries[index]["words"])
            == _h3_dialogue_comparison_text(entry["words"])
        ), None)
        if resolved_index is None:
            return False
        resolved_entry = result_entries[resolved_index]
        if resolved_entry.get("subject_id") != subject_id:
            return False
        result_entry_cursor = resolved_index + 1
        if subject_id is not None and not re.search(
            rf"<Subject\s+{int(subject_id)}>\s*\(S{int(speaker_id)}\)",
            definitions,
            flags=re.IGNORECASE,
        ):
            return False
        cursor = match.end()
    return True


def _h3_voice_binding_contract_satisfied(
    result: str,
    reference_context: Optional[str],
) -> bool:
    """Compatibility wrapper for the full immutable Omni reference contract."""
    return _h3_ref2va_reference_contract_satisfied(result, reference_context)


def _discard_repeated_h3_ref2va_draft(text: str) -> str:
    """Keep a complete native draft if the writer starts replaying it."""
    import re

    starts = [match.start() for match in re.finditer(
        r"(?mi)^[ \t]*subject_definitions[ \t]*:", text,
    )]
    if len(starts) < 2:
        return text

    first, repeated = starts[:2]
    first_draft = text[:repeated].rstrip()
    draft_body = first_draft[first:]
    repeated_body = text[repeated:].rstrip()
    if draft_body.startswith(repeated_body) and _has_complete_h3_ref2va_structure(first_draft):
        return first_draft
    return text


def _has_complete_h3_ref2va_structure(text: str) -> bool:
    """Return true only for one complete, ordered six-field Ref2VA prompt."""
    if not text:
        return False
    import re
    positions = []
    for field in _H3_REF2VA_FIELDS:
        matches = list(re.finditer(rf"(?mi)^\s*{re.escape(field)}\s*:", text))
        if len(matches) != 1:
            return False
        positions.append(matches[0].start())
    return positions == sorted(positions)


def _has_complete_h3_context_structure(text: str) -> bool:
    """Return true only for one complete, ordered three-field H3 prompt."""
    if not text:
        return False
    import re
    positions = []
    for field in _H3_CONTEXT_FIELDS:
        matches = list(re.finditer(rf"(?mi)^\s*{re.escape(field)}\s*:", text))
        if len(matches) != 1:
            return False
        positions.append(matches[0].start())
    return positions == sorted(positions)


def _compile_h3_explicit_dialogue(
    prompt: str,
    reference_context: Optional[str] = None,
) -> str:
    """Compile quotes and bare tags into canonical, speaker-bound H3 dialogue."""
    result = str(prompt or "")
    entries = _extract_h3_source_dialogue_entries(result, reference_context)
    cast_speakers = _h3_explicit_cast_speakers(result)
    if cast_speakers and entries:
        previous_end = 0
        event_order_differs = False
        for entry in entries:
            marker = _h3_source_speaker_marker_match_for_dialogue(
                result, int(entry["start"]), previous_end,
            )
            if marker and marker[2] in cast_speakers and int(entry.get("speaker_id") or 0) != marker[2]:
                event_order_differs = True
            previous_end = max(previous_end, int(entry["end"]))
        if event_order_differs:
            # Cast-list S numbers are source aliases; H3 dialogue IDs follow
            # first vocal-event order. Render those aliases as names in the
            # fallback copy so a reordered cast cannot contradict the emitted
            # (S1), (S2), ... voice tags. The submitted source stays untouched.
            result = _canonicalize_h3_source_cast_markers(result, cast_speakers)
            entries = _extract_h3_source_dialogue_entries(result, reference_context)
    for entry in reversed(entries):
        start = int(entry["start"])
        end = int(entry["end"])
        speaker_id = int(entry.get("speaker_id") or 1)
        subject_id = entry.get("subject_id")
        owner = f"<Subject {subject_id}> " if subject_id is not None else ""
        replacement = (
            f"{owner}(S{speaker_id}) <d>[{entry['language']}] {entry['words']}</d>"
        )
        # Keep the prose around the line, but avoid duplicating an explicit ID
        # immediately preceding an already-tagged source line.
        prefix = result[max(0, start - 60):start]
        import re
        attributed = re.search(
            r"(?:<Subject\s+(?P<subject>\d+)>\s*)?\(S(?P<speaker>\d+)\)"
            r"\s*(?P<verb>(?i:say|says|said|speak|speaks|reply|replies|answer|"
            r"answers|ask|asks|exclaim|exclaims)\s*[:,]?\s*)$",
            prefix,
            flags=re.IGNORECASE,
        )
        if (
            attributed
            and int(attributed.group("speaker")) == speaker_id
            and (
                attributed.group("subject") is None
                if subject_id is None
                else attributed.group("subject") == str(subject_id)
            )
        ):
            # Adaptive enhancement already authored ``Name (Sx) says, <d>``.
            # Normalize the tag contents without appending the same ID again.
            result = result[:start] + f"<d>[{entry['language']}] {entry['words']}</d>" + result[end:]
            continue
        existing = re.search(r"(?:<Subject\s+\d+>\s*)?\(S\d+\)\s*$", prefix, flags=re.IGNORECASE)
        existing_lead = prefix[:existing.start()] if existing else ""
        recipient_marker = bool(re.search(
            r"\b(?:to|for|toward|towards|with|at|from|of)\s*$",
            existing_lead,
            flags=re.IGNORECASE,
        ))
        if existing and not recipient_marker:
            absolute = max(0, start - 60) + existing.start()
            result = result[:absolute] + replacement + result[end:]
        else:
            result = result[:start] + replacement + result[end:]
    return result


def _inject_missing_h3_dialogue(
    result: str,
    prompt: str,
    *,
    ref2va: bool,
    reference_context: Optional[str] = None,
) -> str:
    """Deterministically append omitted literal dialogue to the correct H3 field."""
    requested = _extract_h3_source_dialogue_entries(prompt, reference_context)
    if not requested:
        return result
    existing = set(_extract_h3_dialogue_blocks(result))
    missing = [entry for entry in requested if entry["words"] not in existing]
    if not missing:
        return result
    additions = []
    for index, entry in enumerate(missing, start=1):
        owner = (f"<Subject {entry['subject_id']}>" if entry.get("subject_id") is not None
                 else entry.get("speaker") or "The intended speaker")
        additions.append(
            f"{owner} (S{int(entry.get('speaker_id') or index)}) says exactly once: "
            f"<d>[{entry['language']}] {entry['words']}</d>."
        )
    additions = " ".join(additions)
    additions += (
        " Only the scripted <d> blocks are spoken, including the lines already staged above; outside their intervals, everyone remains "
        "silent with mouths closed, with no other voices or speech-like vocalization."
    )
    field = "detailed_description" if ref2va else "integrated_multimodal_description"
    next_field = "overall_soundscape"
    import re
    pattern = re.compile(
        rf"(?ms)(^\s*{re.escape(field)}\s*:.*?)(?=^\s*{re.escape(next_field)}\s*:)",
    )
    if pattern.search(result or ""):
        return pattern.sub(
            lambda match: match.group(1).rstrip() + " " + additions + "\n",
            result,
            count=1,
        )
    return f"{result or ''}\n{field}: {additions}".strip()


def _inject_h3_generated_dialogue(result: str, fragment: str, *, ref2va: bool) -> str:
    """Insert a focused generated exchange while discarding non-dialogue prose."""
    valid_lines = [
        line.strip()
        for line in str(fragment or "").splitlines()
        if "<d>" in line and "</d>" in line
    ][:3]
    if not valid_lines:
        return result
    addition = (
        " The complete requested exchange is: "
        + " ".join(valid_lines)
        + " No other words are spoken; afterward everyone remains silent with mouths closed."
    )
    field = "detailed_description" if ref2va else "integrated_multimodal_description"
    import re
    pattern = re.compile(
        rf"(?ms)(^\s*{re.escape(field)}\s*:.*?)(?=^\s*overall_soundscape\s*:)",
    )
    if pattern.search(result or ""):
        return pattern.sub(
            lambda match: match.group(1).rstrip() + addition + "\n",
            result,
            count=1,
        )
    return f"{result or ''}\n{field}:{addition}".strip()


def _strip_h3_untagged_dialogue_duplicates(result: str, prompt: str) -> str:
    """Remove summary/narration copies of dialogue that already belongs in <d>."""
    source_lines = _extract_h3_quoted_dialogue(prompt)
    if not source_lines:
        return result
    import re

    def normalized(value: str) -> str:
        return " ".join(value.strip().rstrip(".,!?;:").casefold().split())

    source_values = {normalized(line) for line in source_lines}
    protected: list[str] = []

    def stash(match):
        protected.append(match.group(0))
        return f"@@MAESTRO_H3_DIALOGUE_{len(protected) - 1}@@"

    text = re.sub(
        r"<d>(?:(?!<d>).)*?</d>",
        stash,
        normalize_h3_dialogue_tags(result),
        flags=re.DOTALL | re.IGNORECASE,
    )

    def replace_quote(match):
        value = match.group(1) or match.group(2) or ""
        return "the scripted line" if normalized(value) in source_values else match.group(0)

    text = re.sub(
        r'"([^"\r\n]{1,500})"|\u201c([^\u201d\r\n]{1,500})\u201d',
        replace_quote,
        text,
    )
    for index, block in enumerate(protected):
        text = text.replace(f"@@MAESTRO_H3_DIALOGUE_{index}@@", block)
    return text


def _enforce_h3_soundscape_silence(result: str, prompt: str) -> str:
    """Keep the model from filling dialogue gaps with invented human noises."""
    import re
    _, explicit_audio_fields = _extract_h3_ref2va_audio_sections(prompt)
    if "overall_soundscape" in explicit_audio_fields:
        pattern = re.compile(
            r"(?ms)^\s*overall_soundscape\s*:.*?(?=^\s*non_diegetic_music\s*:|\Z)",
        )
        match = pattern.search(str(result or ""))
        requested_soundscape = explicit_audio_fields["overall_soundscape"].strip()
        if not match or requested_soundscape not in match.group(0):
            replacement = "overall_soundscape: " + requested_soundscape + "\n"
            if match:
                result = pattern.sub(lambda _match: replacement, str(result or ""), count=1)
            else:
                result = str(result or "").rstrip() + "\n" + replacement.rstrip()
    if not _h3_requests_speech(prompt):
        return result

    # Preserve vocal reactions only when the source positively requests one.
    # H3 prompts often say "no voices, whispers, grunts..."; a plain keyword
    # search treated those prohibitions as permission to keep invented party
    # chatter. Ignore quoted dialogue and generic examples such as "a laugh".
    reaction_source = re.sub(r"(?is)<d\b[^>]*>.*?</d\s*>", " ", str(prompt or ""))
    reaction_source = re.sub(r'"[^"\r\n]*"|“[^”\r\n]*”', " ", reaction_source)
    requested_reaction = re.compile(
        r"(?i)\b(?:grunts?|gasps?|screams?|laughs?|laughter|sob\w*|cr(?:y|ies|ied|ying)|"
        r"chuckl\w*|giggl\w*|audible\s+breathing|nonverbal\s+vocal\w*|"
        r"chatter\w*|murmur\w*)\b"
    )
    negated_request = re.compile(
        r"(?i)\b(?:no|not|without|never|avoid|exclude|do\s+not|don't|shouldn't|mustn't)\b"
    )
    example_marker = re.compile(r"(?i)\b(?:such\s+as|for\s+example|e\.g\.)\b")
    for vocal in requested_reaction.finditer(reaction_source):
        boundary = max(
            reaction_source.rfind(mark, 0, vocal.start())
            for mark in (".", "?", "!", ";", "\n")
        )
        prefix = reaction_source[boundary + 1:vocal.start()]
        if negated_request.search(prefix) or example_marker.search(prefix):
            continue
        return result

    # Remove unrequested visual laugh actions as well as soundscape filler.
    # Keep this scoped to the visual field and protect native dialogue and
    # quoted wording so a line that mentions laughter remains verbatim.
    visual_pattern = re.compile(
        r"(?ms)(^\s*integrated_multimodal_description\s*:)(.*?)(?=^\s*(?:overall_soundscape|non_diegetic_music)\s*:)"
    )
    visual_match = visual_pattern.search(str(result or ""))
    if visual_match:
        protected: list[str] = []
        visual = visual_match.group(2)

        def protect_visual_text(match):
            protected.append(match.group(0))
            return f"@@MAESTRO_VISUAL_TEXT_{len(protected) - 1}@@"

        visual = re.sub(
            r"(?is)<d\b[^>]*>.*?</d\s*>|\"[^\"\r\n]*\"|“[^”\r\n]*”",
            protect_visual_text,
            visual,
        )
        source_entries = _unambiguous_h3_context_dialogue_entries(prompt) or []
        owners = list(dict.fromkeys(
            str(entry.get("speaker") or "").strip()
            for entry in source_entries
            if str(entry.get("speaker") or "").strip()
        ))
        aliases_by_owner: dict[str, set[str]] = {}
        for owner in owners:
            aliases_by_owner.setdefault(owner.casefold(), set()).add(owner)
            aliases_by_owner.setdefault(owner.split()[0].casefold(), set()).add(owner)
        visual_aliases = [
            alias for alias, candidates in aliases_by_owner.items()
            if len(candidates) == 1
        ]
        if visual_aliases:
            alias_pattern = "|".join(
                re.escape(alias) for alias in sorted(visual_aliases, key=len, reverse=True)
            )
            verbal_reaction = re.compile(
                rf"(?<![\w])(?P<subject>{alias_pattern})(?![\w])\s*"
                rf"(?:\(S\d+\)\s*)?(?P<verb>chuckles?|chuckled|chuckling|"
                rf"giggles?|giggled|giggling|laughs?|laughed|laughing)\b",
                flags=re.IGNORECASE,
            )

            def neutralize_visual_reaction(match):
                word = match.group("verb")
                replacement = (
                    "smiling" if word.casefold() in {"chuckling", "giggling", "laughing"}
                    else "smiled" if word.casefold() in {"chuckled", "giggled", "laughed"}
                    else "smiles"
                )
                if word[:1].isupper():
                    replacement = replacement.capitalize()
                prefix = match.group(0)[:match.start("verb") - match.start()]
                return prefix + replacement

            visual = verbal_reaction.sub(neutralize_visual_reaction, visual)
        for index, value in enumerate(protected):
            visual = visual.replace(f"@@MAESTRO_VISUAL_TEXT_{index}@@", value)
        result = (
            str(result or "")[:visual_match.start(2)]
            + visual
            + str(result or "")[visual_match.end(2):]
        )

    pattern = re.compile(
        r"(?ms)(^\s*overall_soundscape\s*:)(.*?)(?=^\s*non_diegetic_music\s*:)",
    )
    match = pattern.search(str(result or ""))
    if not match:
        return result
    content = match.group(2).strip()
    if "overall_soundscape" in explicit_audio_fields and not re.search(
        r"(?i)\b(?:grunts?|gasps?|screams?|laughs?|laughter|sob\w*|cr(?:y|ies|ied|ying)|"
        r"chuckl\w*|giggl\w*|audible\s+breathing|nonverbal\s+vocal\w*|"
        r"chatter\w*|murmur\w*|voice\w*|speech|conversation|talk\w*)\b",
        explicit_audio_fields["overall_soundscape"],
    ):
        silence_clause = (
            "Outside the tagged dialogue, no human voices, whispers, grunts, audible breathing, "
            "or speech-like vocalizations occur"
        )
        if silence_clause.casefold() not in content.casefold():
            content = content.rstrip(" .") + ". " + silence_clause + "."
        return result[:match.start()] + match.group(1) + " " + content + "\n" + result[match.end():]
    sentences = re.split(r"(?<=[.!?])\s+", content)
    kept = []
    for sentence in sentences:
        has_negation = re.search(r"(?i)\b(?:no|not|without|never)\b", sentence)
        if has_negation:
            kept.append(sentence.strip())
            continue
        # Remove only comma/semicolon clauses that introduce vocal filler so a
        # mixed sentence keeps its impacts, ambience, and debris sounds.
        safe_segments = [
            segment.strip()
            for segment in re.split(r"[,;]", sentence)
            if segment.strip()
            and not re.search(
                r"(?i)\b(?:grunt|gasp|whisper|scream|laugh|breath|voice|speech-like|"
                r"chatter|conversation|murmur|talk)\w*\b",
                segment,
            )
        ]
        safe_segments = [
            re.sub(r"(?i)^(?:and|or|but)\s+", "", segment).strip()
            for segment in safe_segments
        ]
        if safe_segments:
            kept.append(", ".join(safe_segments))
    kept.append(
        "Outside the tagged dialogue, no human voices, whispers, grunts, audible breathing, "
        "or speech-like vocalizations occur"
    )
    replacement = match.group(1) + " " + ". ".join(part.rstrip(".") for part in kept) + ".\n"
    return result[:match.start()] + replacement + result[match.end():]


def _enforce_h3_music_request(
    result: str,
    prompt: str,
    reference_context: Optional[str],
) -> str:
    """Do not turn visual words such as 'cinematic' into an invented score."""
    import re
    _, explicit_audio_fields = _extract_h3_ref2va_audio_sections(prompt)
    if "non_diegetic_music" in explicit_audio_fields:
        replacement = "non_diegetic_music: " + explicit_audio_fields["non_diegetic_music"].strip()
        pattern = re.compile(r"(?ms)^\s*non_diegetic_music\s*:.*\Z")
        if pattern.search(str(result or "")):
            return pattern.sub(lambda _match: replacement, str(result or ""), count=1)
        return str(result or "").rstrip() + "\n" + replacement
    requests_music = bool(
        re.search(
            r"(?i)\b(?:music|song|score|soundtrack|orchestra|orchestral|instrumental|melody|theme)\b",
            str(prompt or ""),
        )
    )
    mapped_music = bool(
        re.search(
            r"(?i)(?:AUDIO REUSE / PERFORMANCE DRIVER|Sound / music style|intent=AUDIO REFERENCE)",
            str(reference_context or ""),
        )
    )
    if requests_music or mapped_music:
        return result
    return re.sub(
        r"(?ms)^\s*non_diegetic_music\s*:.*\Z",
        "non_diegetic_music: N/A",
        str(result or ""),
    )


def _build_h3_ref2va_tagged_fallback(
    prompt: str,
    reference_context: Optional[str],
    *,
    duration_seconds: Optional[float] = None,
    planning_style: str = "faithful",
    rejection_reasons: Optional[list[str]] = None,
) -> str:
    """Create a deterministic six-field fallback when the local LLM loops."""
    import re
    from services.h3_prompt_budget import H3PromptBudgetError
    from services.h3_dialogue_source import unclosed_h3_spoken_quote_error

    source_error = unclosed_h3_spoken_quote_error(prompt)
    if source_error:
        raise H3PromptBudgetError(source_error)
    request_prompt, explicit_audio_fields = _extract_h3_ref2va_audio_sections(prompt)

    from services.studio_enhancement import record_review_warning
    if rejection_reasons:
        reason_text = "; ".join(str(reason) for reason in rejection_reasons if str(reason).strip())
        record_review_warning(
            "The AI draft was rejected: " + reason_text
            + ". Review the source-based draft before generating."
        )
    else:
        record_review_warning("The AI draft did not produce a valid H3 reference prompt. Review the source-based draft before generating.")
    if has_h3_performance_audio(reference_context):
        definitions, retention = _canonical_h3_ref2va_subject_fields(reference_context, {})
        request = _compile_h3_explicit_dialogue(request_prompt, reference_context).strip()
        performance_fallback = enforce_h3_performance_audio(
            f"subject_definitions: {definitions}\n"
            "summary: [reference generation + audio reuse] The requested visual performance.\n"
            f"retention_analysis: {retention}\n"
            "detailed_description: The target video maintains the requested visual style. "
            f"[Shot 1] {request}\n"
            f"overall_soundscape: {explicit_audio_fields.get('overall_soundscape', 'The supplied target soundtrack.')}\n"
            f"non_diegetic_music: {explicit_audio_fields.get('non_diegetic_music', 'N/A')}"
        )
        return performance_fallback
    manifest = _parse_h3_ref2va_subject_manifest(reference_context)
    speaker_map = _h3_ref2va_subject_speaker_map(prompt, reference_context)
    subject_mapping, retention_mapping = _canonical_h3_ref2va_subject_fields(
        reference_context,
        speaker_map,
    )
    request = _compile_h3_explicit_dialogue(request_prompt, reference_context)
    request_text = request.strip()
    if request_text and request_text[-1] not in ".!?":
        request_text += "."
    adaptive = planning_style == "adaptive"
    requests_speech = _h3_requests_speech(prompt)
    from services.dialogue_writing import dialogue_forbidden
    speech_forbidden = dialogue_forbidden(prompt)
    has_voice_reference = any(subject.get("audios") for subject in manifest)
    context_text = str(reference_context or "")
    motion_labels = sorted(set(re.findall(
        r"(?mi)^\s*(<Video\s+\d+>)\s+provides\s+motion\b", context_text
    )))
    for label, description in _h3_ref2va_reference_rows(reference_context):
        if label.startswith("<Video") and re.search(
            r"(?i)\b(?:video_intent|intent)\s*=\s*motion\b|"
            r"\b(?:motion|camera|composition)\s+reference\b",
            description,
        ):
            motion_labels.append(label)
    motion_labels = sorted(set(motion_labels), key=lambda label: int(re.search(r"\d+", label).group()))
    motion_clause = (
        " Use " + ", ".join(motion_labels)
        + " as the requested motion, camera, composition, or timing reference. Preserve visible source movement and framing where requested; do not assert or invent source actions or events absent from the supplied prompt."
        if motion_labels
        else ""
    )
    has_identity_picture = any(subject.get("pictures") for subject in manifest)
    identity_picture_clause = (
        " Character identity pictures define appearance only; they do not transfer their original background, framing, pose, or opening still."
        if has_identity_picture
        else ""
    )
    composition_labels = sorted(set(re.findall(
        r"(?mi)^\s*(<Picture\s+\d+>)\s+is\s+a\s+composition\s+and\s+blocking\s+reference\b",
        context_text,
    )), key=lambda label: int(re.search(r"\d+", label).group()))
    composition_clause = (
        " Use " + ", ".join(composition_labels)
        + " for the requested composition and blocking, not as a character identity source."
        if composition_labels
        else ""
    )
    timed_clause = (
        "Place each tagged line only after every action that causes or motivates it and before "
        "any consequence the source puts after it. Let the source action order determine speech "
        "timing; do not invent an absolute start time. Preserve only requested nonverbal reactions "
        "such as a laugh as actions and sounds, without turning them into extra words."
        if adaptive and requests_speech
        else (
            "Preserve every requested action and nonverbal reaction in source order; do not invent "
            "actions or events."
            if adaptive
            else _build_h3_timed_silence_clause(prompt, duration_seconds)
        )
    )
    paired_audio = re.search(
        r"(?i)(<Audio\s+\d+>)\s+is\s+the\s+soundtrack\s+paired\s+with\s+<Video\s+\d+>",
        context_text,
    )
    if requests_speech:
        speech_boundary = (
            "The tagged dialogue is the only speech; add no other spoken words or speech-like "
            "vocalizations. Preserve explicitly requested nonverbal reactions."
            if adaptive
            else "The scripted dialogue is the only speech; all mouths remain closed before and after it."
        )
        dialogue_boundary = (
            " Each tagged dialogue block is spoken exactly once by its adjacent mapped speaker only; "
            "no other subject repeats, echoes, mouths, or paraphrases another subject's line."
        )
    elif speech_forbidden:
        speech_boundary = "No spoken words or speech-like vocalizations, as requested."
        dialogue_boundary = ""
    elif paired_audio:
        speech_boundary = (
            "Preserve the supplied soundtrack's vocal/nonvocal content; do not add new spoken words "
            "or speech-like vocalizations."
        )
        dialogue_boundary = ""
    else:
        speech_boundary = (
            "Do not add new spoken words or speech-like vocalizations. "
            "Preserve explicitly requested nonverbal reactions."
        )
        dialogue_boundary = ""

    sound_effect_audio = re.search(
        r"(?i)<Audio\s+\d+>\s+(?:is|supplies)\s+(?:a\s+)?(?:reusable\s+)?sound[- ]effect\s+reference",
        context_text,
    )
    sound_requested = bool(re.search(
        r"(?i)\b(?:sound|audio|soundtrack|music|ambience|ambiance|foley|sound effects?)\b",
        request_prompt,
    ))
    if "overall_soundscape" in explicit_audio_fields:
        soundscape = explicit_audio_fields["overall_soundscape"].strip()
        if paired_audio:
            soundscape += (
                f"\nUse {paired_audio.group(1)} as a reference for the supplied soundtrack "
                "and its audible timing."
            )
    elif paired_audio:
        soundscape = (
            f"Use {paired_audio.group(1)} as a reference for the supplied soundtrack and its audible timing."
        )
    elif sound_effect_audio:
        soundscape = "Use the supplied sound-effect reference only for explicitly requested sounds."
    elif requests_speech:
        soundscape = "Render the requested dialogue clearly; do not add unrequested voices or generic ambience."
    elif speech_forbidden or sound_requested:
        soundscape = "Include only sounds explicitly requested by the prompt."
    else:
        soundscape = "N/A"

    summary_dialogue = " and explicitly tagged dialogue" if requests_speech else ""
    voice_clause = (
        " Voice references supply vocal identity, timbre, emotion, and delivery only; reject source room tone, "
        "reverberation, echo, background noise, microphone coloration, and spatial acoustics, and render "
        "each requested voice inside the target environment."
        if requests_speech and has_voice_reference
        else ""
    )
    task_types = "reference generation"
    if has_voice_reference:
        task_types += " + audio reference"
    return (
        f"subject_definitions: {subject_mapping}\n"
        f"summary: [{task_types}] A finished video matching the requested action, identity, "
        f"setting{summary_dialogue}.\n"
        f"retention_analysis: {retention_mapping}\n"
        "detailed_description: The target video maintains the requested visual style, lighting, "
        "color, and cinematic texture. "
        f"[Shot 1] The finished target video follows this request: {request_text}{identity_picture_clause}"
        f"{composition_clause}{motion_clause} {speech_boundary}{dialogue_boundary} {timed_clause}\n"
        f"overall_soundscape: {soundscape}{voice_clause}\n"
        f"non_diegetic_music: {explicit_audio_fields.get('non_diegetic_music', 'N/A').strip()}"
    )


def _build_h3_context_fallback(
    prompt: str,
    *,
    has_start_image: bool,
    reference_context: Optional[str] = None,
    duration_seconds: Optional[float] = None,
    planning_style: str = "faithful",
) -> str:
    """Create a deterministic three-field fallback for ordinary H3 Base."""
    from services.studio_enhancement import record_review_warning
    record_review_warning("The AI draft did not produce a valid H3 frame prompt. Review the source-based draft before generating.")
    alignment = str(reference_context or "").strip()
    if alignment:
        alignment += "\n\n"
    elif has_start_image:
        alignment = (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> "
            "(from [Shot 1]) is fully referenced.\n\n"
        )
    request = _compile_h3_explicit_dialogue(prompt)
    adaptive = planning_style == "adaptive"
    requests_speech = _h3_requests_speech(prompt)
    timed_clause = (
        "Place each tagged line only after every action that causes or motivates it and before "
        "any consequence the source puts after it. Let the source action order determine speech "
        "timing; do not invent an absolute start time. Preserve requested nonverbal reactions "
        "such as a laugh as actions and sounds, without turning them into extra words."
        if adaptive and requests_speech
        else (
            "Preserve every requested action and nonverbal reaction in source order; do not invent "
            "spoken words or an absolute speech time."
            if adaptive
            else _build_h3_timed_silence_clause(prompt, duration_seconds)
        )
    )
    speech_boundary = (
        (
            "The tagged dialogue is the only speech; add no other spoken words or speech-like "
            "vocalizations. Preserve explicitly requested nonverbal reactions."
            if requests_speech
            else "Add no spoken words or speech-like vocalizations. Preserve explicitly requested "
            "nonverbal reactions."
        )
        if adaptive
        else "The scripted dialogue is the only speech; all mouths remain closed before and after it."
    )
    sound_boundary = (
        "Outside tagged dialogue, add no spoken words or speech-like vocalizations; preserve only "
        "explicitly requested nonverbal reactions."
        if adaptive
        else "Outside tagged dialogue there are no human voices, whispers, grunts, audible breathing, or speech-like vocalizations."
    )
    return (
        f"{alignment}integrated_multimodal_description: [Shot 1] {request} {speech_boundary} "
        f"{timed_clause}\n\n"
        "overall_soundscape: Continuous scene-appropriate ambience and synchronized practical "
        "sound effects begin at the first frame and continue naturally underneath dialogue. "
        f"{sound_boundary}\n\n"
        "non_diegetic_music: N/A"
    )


def _clean_enhance_output(text: str, preserve_structure: bool = False) -> str:
    """Strip markdown formatting, headers, explanation, and repetition loops from enhance output."""
    import re
    # Writers sometimes wrap Context-IR in a Markdown code block. Its fence
    # is presentation, not part of the native H3 prompt. Keep inline literals.
    text = re.sub(r'^\s*`{3,}(?:[\w.+-]+)?[ \t]*$', '', text, flags=re.MULTILINE)
    # Remove markdown bold/headers
    if preserve_structure:
        text = text.replace('**', '')
    else:
        text = re.sub(r'\*\*.*?\*\*:?\s*', '', text)
    # Remove markdown headers
    if preserve_structure:
        text = re.sub(r'^\s*#{1,4}\s*', '', text, flags=re.MULTILINE)
    else:
        text = re.sub(r'^#{1,4}\s+.*$', '', text, flags=re.MULTILINE)
    # Remove horizontal rules
    text = re.sub(r'^---+\s*$', '', text, flags=re.MULTILINE)
    # Remove common label prefixes the model adds
    text = re.sub(r'^(?:Edit Prompt|Enhanced Prompt|Prompt|Output|Result|Enhancement Logic|Here is)[:\s]*', '', text, flags=re.IGNORECASE)
    # Remove leading/trailing quotes if the entire output is quoted
    text = text.strip()
    if text.startswith('"') and text.endswith('"') and text.count('"') == 2:
        text = text[1:-1]
    # Collapse excessive blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)

    # H3 Context-IR legitimately repeats subject and reference labels across
    # sections. Structure validation/retry handles malformed H3 output without
    # destroying those mappings.
    cleaned = text.strip()
    if preserve_structure:
        return cleaned

    # Detect and truncate repetition loops: if any 20+ char substring repeats 3+ times, keep only the first occurrence
    for chunk_len in range(30, 15, -1):
        if len(cleaned) < chunk_len * 3:
            continue
        for start in range(len(cleaned) - chunk_len * 2):
            chunk = cleaned[start:start + chunk_len]
            if chunk in cleaned[start + chunk_len:start + chunk_len * 3]:
                # Found a repeating pattern — truncate at the first repetition
                cleaned = cleaned[:start + chunk_len].rstrip('. ,;') + '.'
                print(f"[Enhance] Truncated repetition loop at position {start} (pattern: '{chunk[:40]}...')")
                return cleaned

    return cleaned


def describe_image(
    image_path: str,
    prompt: str = "Describe this image in detail for use as a video generation prompt.",
    max_new_tokens: int = 256,
) -> str:
    """Describe an image by sending the image itself to a vision model.

    This used to pass only the file's *name* to a text model, which duly
    returned a confident description of a picture it had never seen. A
    text-only model is refused instead: an invented description is worse
    than an error, because nothing downstream can tell the two apart.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    if is_loaded() and not _vision_available:
        raise RuntimeError(
            f"The loaded model ({_model_id or 'unknown'}) cannot accept images. "
            "Load a vision-capable model to describe one."
        )

    return generate(
        prompt=prompt,
        system_prompt="You are a helpful assistant that generates creative, detailed video prompts.",
        image_paths=[image_path],
        max_new_tokens=max_new_tokens,
        temperature=0.4,
    )


def _section_hints(section: str) -> str:
    """Return cinematic variation hints based on section type."""
    hints = {
        "intro": "establishing wide shot, slow reveal, atmospheric, moody lighting",
        "verse": "medium shots, storytelling, character focus, steady camera",
        "chorus": "dynamic angles, fast cuts, peak energy, bold colors, wide and close-up mix",
        "bridge": "change of scenery, dreamy or surreal, unique angle, slow motion",
        "outro": "pulling back, reflective, fading light, wide shot",
        "instrumental": "abstract visuals, dramatic camera sweep, focus on environment",
    }
    return hints.get(section, "creative angle, vivid scene")


def _build_clip_description(clip: dict, index: int, lyrics: Optional[list] = None) -> str:
    """Build a rich description for a single clip."""
    start = clip.get("start", 0)
    end = clip.get("end", 0)
    section = clip.get("section_label", "verse")
    energy = clip.get("energy", 0.5)

    if energy > 0.7:
        energy_word = "very high energy, intense"
    elif energy > 0.5:
        energy_word = "high energy, dynamic"
    elif energy > 0.3:
        energy_word = "moderate energy, steady"
    else:
        energy_word = "low energy, calm"

    clip_lyrics = ""
    if lyrics:
        matching = [l["text"] for l in lyrics
                   if l["start"] < end and l["end"] > start]
        if matching:
            clip_lyrics = f'\n   Lyrics: "{" ".join(matching)}"'

    hints = _section_hints(section)
    return (
        f"Clip {index + 1} ({start:.1f}s-{end:.1f}s): {section} section, {energy_word}.\n"
        f"   Cinematic direction: {hints}{clip_lyrics}"
    )


def plan_clip_prompts(
    clips: list,
    style_prompt: str,
    lyrics: Optional[list] = None,
    bpm: float = 120.0,
    max_new_tokens: int = 150,
    use_lyrics_context: bool = False,
) -> list:
    """Generate per-clip video prompts based on audio analysis and style.

    Processes clips in small batches so the small LLM can produce varied output.

    Args:
        clips: List of dicts with keys: start, end, section_label, energy, suggested_prompt_hint
        style_prompt: Overall style/concept for the video
        lyrics: Optional list of dicts with keys: start, end, text
        bpm: Song BPM
        max_new_tokens: Max tokens per clip prompt

    Returns:
        List of prompt strings, one per clip
    """
    if not clips:
        return []

    import re
    from services.director.lyrics_context import lyrics_context_enabled, lyric_visual_policy
    use_lyrics_context = lyrics_context_enabled(use_lyrics_context)

    BATCH_SIZE = 100  # Process all clips at once so the LLM sees the full song arc
    all_prompts = []

    # Camera/action variety pool to inject into prompts
    camera_angles = [
        "low angle looking up", "overhead bird's eye view", "close-up detail shot",
        "wide establishing shot", "Dutch angle tilted frame", "tracking shot following action",
        "slow dolly push-in", "handheld shaky cam energy", "profile silhouette shot",
        "over-the-shoulder perspective", "sweeping crane shot", "ground-level shot",
    ]

    system_prompt = (
        "You are an expert music video director. Write vivid, UNIQUE video generation prompts. "
        "Each prompt must describe a DIFFERENT visual scene with specific camera angle, lighting, "
        "action, and composition. NEVER repeat the same description twice. "
        "Vary camera movements, subject framing, and visual mood between clips. "
        "Output numbered prompts like '1. prompt text'. Keep each under 40 words. "
        "Output ONLY the numbered prompts, nothing else."
    ) + "\n" + lyric_visual_policy(use_lyrics_context)

    for batch_start in range(0, len(clips), BATCH_SIZE):
        batch = clips[batch_start:batch_start + BATCH_SIZE]
        batch_size = len(batch)

        clip_descriptions = []
        for j, clip in enumerate(batch):
            global_idx = batch_start + j
            desc = _build_clip_description(clip, global_idx, lyrics if use_lyrics_context else None)
            # Suggest a specific camera angle to encourage variety
            angle = camera_angles[global_idx % len(camera_angles)]
            desc += f"\n   Suggested camera: {angle}"
            clip_descriptions.append(desc)

        clips_text = "\n".join(clip_descriptions)

        user_prompt = (
            f"Music video concept: {style_prompt}\n"
            f"Song tempo: {bpm:.0f} BPM\n\n"
            f"Write {batch_size} UNIQUE video prompts for these clips:\n\n"
            f"{clips_text}\n\n"
            f"Each prompt must be visually DIFFERENT. Use the suggested camera angles. Go:"
        )

        tokens_for_batch = max(max_new_tokens, batch_size * 80 + 1024)

        raw = generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            max_new_tokens=tokens_for_batch,
            temperature=0.8,
        )

        # Parse numbered lines
        batch_prompts = []
        for line in raw.split("\n"):
            line = line.strip()
            if not line:
                continue
            cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
            if cleaned and len(cleaned) > 10:
                batch_prompts.append(cleaned)

        # Pad short batches with style-based fallbacks
        while len(batch_prompts) < batch_size:
            idx = batch_start + len(batch_prompts)
            clip = clips[idx] if idx < len(clips) else {}
            section = clip.get("section_label", "verse")
            angle = camera_angles[idx % len(camera_angles)]
            batch_prompts.append(
                f"{style_prompt}, {section} section, {angle}, cinematic lighting"
            )
        batch_prompts = batch_prompts[:batch_size]

        all_prompts.extend(batch_prompts)
        print(f"[LLM] Planned prompts for clips {batch_start + 1}-{batch_start + batch_size}")

    return all_prompts[:len(clips)]


# Fixed angle categories for start image generation
ANGLE_CATEGORIES = [
    ("wide_establishing", "wide establishing shot, full body visible, environment and background prominent"),
    ("medium_subject", "medium shot, waist-up framing, subject centered, moderate background detail"),
    ("close_up", "close-up shot, face and upper body, shallow depth of field, intimate framing"),
    ("dynamic_angle", "dramatic low angle or Dutch tilt, dynamic perspective, bold composition"),
]


def plan_angle_prompts(
    style_prompt: str,
    num_angles: int = 4,
) -> list:
    """Generate image-edit prompts for camera angle variations of a reference image.

    Uses the LLM to refine each angle category into a short prompt that
    incorporates the user's style description.

    Args:
        style_prompt: Overall visual style/concept from the user
        num_angles: Number of angle variations (default 4)

    Returns:
        List of image-edit prompt strings, one per angle
    """
    angles = ANGLE_CATEGORIES[:num_angles]

    angle_list = "\n".join(
        f"{i + 1}. {name}: {desc}"
        for i, (name, desc) in enumerate(angles)
    )

    system_prompt = (
        "You are an image composition director. Write short image-edit prompts that describe "
        "how to reframe a reference image into different camera angles. "
        "Each prompt should be under 30 words and describe the framing, angle, and mood. "
        "Incorporate the user's style into each prompt. "
        "Output numbered prompts like '1. prompt text'. Output ONLY the numbered prompts."
    )
    from services.image_prompt_style import IMAGE_STYLE_GUIDANCE

    system_prompt += "\n\n" + IMAGE_STYLE_GUIDANCE

    user_prompt = (
        f"Visual style: {style_prompt}\n\n"
        f"Write {len(angles)} image-edit prompts to create these camera angle variations "
        f"of a reference image:\n\n{angle_list}\n\n"
        f"Each prompt should describe the camera angle and incorporate the visual style. Go:"
    )

    raw = generate(
        prompt=user_prompt,
        system_prompt=system_prompt,
        max_new_tokens=len(angles) * 60,
        temperature=0.7,
    )

    import re
    prompts = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
        if cleaned and len(cleaned) > 10:
            prompts.append(cleaned)

    # Pad with descriptive fallbacks if LLM output was too short
    while len(prompts) < len(angles):
        idx = len(prompts)
        name, desc = angles[idx]
        prompts.append(f"{style_prompt}, {desc}")
    prompts = prompts[:len(angles)]

    print(f"[LLM] Planned {len(prompts)} angle prompts")
    return prompts


# ---------------------------------------------------------------------------
# Song section classification via LLM
# ---------------------------------------------------------------------------

_VALID_SECTION_LABELS = {"intro", "verse", "chorus", "bridge", "outro", "instrumental"}

# Label normalization: maps common LLM output keywords to valid labels.
# Checked in order — "pre-chorus"/"pre chorus" must match before "chorus".
_LABEL_MAP = [
    ("intro", "intro"),
    ("outro", "outro"),
    ("pre-chorus", "bridge"),
    ("pre chorus", "bridge"),
    ("bridge", "bridge"),
    ("hook", "chorus"),
    ("chorus", "chorus"),
    ("verse", "verse"),
    ("instrumental", "instrumental"),
]


def _format_transcript(lyrics: list) -> str:
    """Format lyrics as a timestamped list with repetition and speaker markers.

    Detects lines that appear multiple times in the song (strong chorus signal)
    and includes speaker tags from diarization when available.
    """
    import re as _re

    # Collect texts with timestamps and speaker
    entries = []
    for lyr in lyrics:
        text = lyr.get("text", "").strip()
        if not text:
            continue
        start = int(lyr.get("start", 0))
        speaker = lyr.get("speaker")
        entries.append((start, text, speaker))

    if not entries:
        return ""

    # Count normalized occurrences to find repeated lyrics
    def _normalize(t: str) -> str:
        return _re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()

    norm_counts: dict = {}
    for _, text, _ in entries:
        key = _normalize(text)
        if key:
            norm_counts[key] = norm_counts.get(key, 0) + 1

    # Build formatted lines with speaker tag, repetition marker
    lines = []
    for start, text, speaker in entries:
        m, s = divmod(start, 60)
        key = _normalize(text)
        tags = []
        if speaker:
            tags.append(f"[{speaker}]")
        if norm_counts.get(key, 0) >= 2:
            tags.append("[REPEATS]")
        suffix = "  " + " ".join(tags) if tags else ""
        lines.append(f"{m}:{s:02d}  {text}{suffix}")
    return "\n".join(lines)


def _deloop_sections(llm_sections: list) -> list:
    """Truncate if the LLM falls into a repeating pattern (length 2-4).

    Requires 3+ repetitions — 2x is normal in real songs (e.g.
    Verse→Chorus→Verse→Chorus or Pre-Chorus→Chorus→Bridge→Chorus).
    """
    if len(llm_sections) <= 6:
        return llm_sections

    labels = [s["label"] for s in llm_sections]
    for pattern_len in range(2, 5):
        for start_idx in range(3, len(labels) - pattern_len * 3 + 1):
            pattern = labels[start_idx:start_idx + pattern_len]
            repeats = 1
            pos = start_idx + pattern_len
            while pos + pattern_len <= len(labels):
                if labels[pos:pos + pattern_len] == pattern:
                    repeats += 1
                    pos += pattern_len
                else:
                    break
            if repeats >= 3:
                print(f"[LLM] Detected {repeats}x repeating pattern {pattern} "
                      f"at section {start_idx + 1}, truncating")
                return llm_sections[:start_idx]
    return llm_sections


def _normalize_label(raw: str) -> str:
    """Map a raw LLM section label to a valid label."""
    raw = raw.lower()
    for keyword, label in _LABEL_MAP:
        if keyword in raw:
            return label
    return "verse"


# ---------------------------------------------------------------------------
# Speaker diarization helpers for section refinement
# ---------------------------------------------------------------------------

def _build_speaker_runs(lyrics):
    """Find sustained speaker blocks from diarized lyrics.

    Groups consecutive lines by speaker.  Single-line interjections
    (ad-libs, backing vocals) are absorbed into the surrounding block
    to avoid spurious section splits.

    Returns list of dicts [{speaker, start, end, lines}, ...] sorted by time.
    """
    sorted_lyrs = sorted(
        [l for l in lyrics if l.get("speaker") and l.get("text", "").strip()],
        key=lambda l: float(l.get("start", 0)),
    )
    if not sorted_lyrs:
        return []

    # Phase 1: raw consecutive runs
    runs = []
    for lyr in sorted_lyrs:
        spk = lyr["speaker"]
        t = float(lyr.get("start", 0))
        if runs and runs[-1]["speaker"] == spk:
            runs[-1]["end"] = t
            runs[-1]["lines"] += 1
        else:
            runs.append({"speaker": spk, "start": t, "end": t, "lines": 1})

    if len(runs) <= 1:
        return runs

    # Phase 2: absorb single-line interjections into the previous block
    merged = [runs[0]]
    for r in runs[1:]:
        if r["lines"] <= 1:
            merged[-1]["end"] = r["end"]
            merged[-1]["lines"] += r["lines"]
        else:
            merged.append(r)

    # Phase 3: merge consecutive same-speaker blocks created by absorption
    final = [merged[0]]
    for r in merged[1:]:
        if r["speaker"] == final[-1]["speaker"]:
            final[-1]["end"] = r["end"]
            final[-1]["lines"] += r["lines"]
        else:
            final.append(r)

    return final


def _identify_chorus_speaker(lyrics):
    """Identify which speaker tends to sing repeated/hook lines.

    Returns (speaker_id, repeat_ratio) or (None, 0) if no clear signal.
    The speaker with the highest fraction of globally-repeated lines
    is the likely chorus/hook performer.
    """
    import re as _re

    def _norm(t):
        return _re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()

    # Count all normalised lines globally
    global_counts: dict = {}
    for lyr in lyrics:
        text = lyr.get("text", "").strip()
        if not text:
            continue
        key = _norm(text)
        if len(key) > 5:
            global_counts[key] = global_counts.get(key, 0) + 1

    # Per-speaker stats
    speaker_stats: dict = {}
    for lyr in lyrics:
        spk = lyr.get("speaker")
        text = lyr.get("text", "").strip()
        if not spk or not text:
            continue
        key = _norm(text)
        if spk not in speaker_stats:
            speaker_stats[spk] = {"total": 0, "repeated": 0}
        speaker_stats[spk]["total"] += 1
        if len(key) > 5 and global_counts.get(key, 0) >= 2:
            speaker_stats[spk]["repeated"] += 1

    if len(speaker_stats) < 2:
        return None, 0

    for s in speaker_stats.values():
        s["ratio"] = s["repeated"] / s["total"] if s["total"] > 0 else 0

    best = max(speaker_stats, key=lambda k: speaker_stats[k]["ratio"])

    # Need a meaningful repeat ratio (>= 10%) to call someone the hook singer
    if speaker_stats[best]["ratio"] < 0.10:
        return None, 0

    # Must be noticeably higher than the next speaker
    ratios = sorted(speaker_stats.values(), key=lambda s: s["ratio"], reverse=True)
    if len(ratios) >= 2 and ratios[0]["ratio"] - ratios[1]["ratio"] < 0.05:
        return None, 0

    return best, speaker_stats[best]["ratio"]


def _refine_sections_with_speakers(sections, lyrics, duration):
    """Split long verse/bridge sections at sustained speaker-change points.

    After the initial repetition-based structure is built, this function
    looks for sections longer than 20 s that contain multiple speaker
    blocks.  When found it subdivides them — the speaker with the most
    repeated lines is labelled as singing hooks/choruses.
    """
    chorus_spk, chorus_ratio = _identify_chorus_speaker(lyrics)

    runs = _build_speaker_runs(lyrics)
    unique_speakers = set(r["speaker"] for r in runs)

    if len(unique_speakers) < 2:
        return sections

    if chorus_spk:
        print(f"[Sections] Hook speaker: {chorus_spk} "
              f"({chorus_ratio:.0%} repeat ratio)")

    refined = []
    verse_num = 0

    for i, sec in enumerate(sections):
        sec_start = sec["start"]
        sec_end = sections[i + 1]["start"] if i + 1 < len(sections) else duration
        sec_label = sec["label"]

        # Only split long verse / bridge sections
        if sec_label not in ("verse", "bridge") or (sec_end - sec_start) < 20:
            if sec_label == "verse":
                verse_num += 1
                sec = dict(sec)
                sec["display_label"] = f"Verse {verse_num}"
            refined.append(sec)
            continue

        # Speaker runs overlapping this section (>= 2 lines each)
        sec_runs = [
            r for r in runs
            if r["end"] > sec_start - 1 and r["start"] < sec_end
            and r["lines"] >= 2
        ]

        if len(sec_runs) < 2:
            if sec_label == "verse":
                verse_num += 1
                sec = dict(sec)
                sec["display_label"] = f"Verse {verse_num}"
            refined.append(sec)
            continue

        print(f"[Sections] Splitting {sec.get('display_label', sec_label)} "
              f"({sec_end - sec_start:.0f}s) into {len(sec_runs)} sub-sections")

        for j, run in enumerate(sec_runs):
            # First sub-section keeps the original section start time
            sub_start = sec_start if j == 0 else int(run["start"])
            sub_end = (
                int(sec_runs[j + 1]["start"]) if j + 1 < len(sec_runs)
                else sec_end
            )

            if sub_end - sub_start < 5:
                continue  # too short — replace_sections_with_structure merges < 5 s

            if chorus_spk and run["speaker"] == chorus_spk:
                refined.append({
                    "label": "chorus",
                    "display_label": "Hook",
                    "start": sub_start,
                })
            else:
                verse_num += 1
                refined.append({
                    "label": "verse",
                    "display_label": f"Verse {verse_num}",
                    "start": sub_start,
                })

    return refined if len(refined) >= 3 else sections


def _classify_by_speakers(lyrics, duration):
    """Build song structure purely from speaker diarization.

    Fallback when repetition detection finds no chorus pattern but
    we have 2+ speakers.  Creates section boundaries at sustained
    speaker changes and uses repetition ratio to label hooks.
    """
    runs = _build_speaker_runs(lyrics)
    unique_speakers = set(r["speaker"] for r in runs)

    if len(unique_speakers) < 2 or len(runs) < 3:
        return []

    chorus_spk, _ = _identify_chorus_speaker(lyrics)

    sections = []
    verse_num = 0

    # Detect intro (instrumental gap before first lyric)
    first_lyric_time = None
    for lyr in sorted(lyrics, key=lambda l: float(l.get("start", 0))):
        if lyr.get("text", "").strip():
            first_lyric_time = float(lyr.get("start", 0))
            break
    if first_lyric_time and first_lyric_time > 3:
        sections.append({"label": "intro", "display_label": "Intro", "start": 0})

    last_lyric_time = max(
        float(l.get("start", 0)) for l in lyrics if l.get("text", "").strip()
    )

    for i, run in enumerate(runs):
        run_end = runs[i + 1]["start"] if i + 1 < len(runs) else (last_lyric_time + 2)
        if run_end - run["start"] < 5:
            continue

        if chorus_spk and run["speaker"] == chorus_spk:
            sections.append({
                "label": "chorus",
                "display_label": "Hook",
                "start": int(run["start"]),
            })
        else:
            verse_num += 1
            sections.append({
                "label": "verse",
                "display_label": f"Verse {verse_num}",
                "start": int(run["start"]),
            })

    # Detect outro
    if duration - last_lyric_time > 10:
        sections.append({
            "label": "outro",
            "display_label": "Outro",
            "start": int(last_lyric_time) + 2,
        })

    if sections:
        print(f"[Classification] Speaker-based structure ({len(sections)} sections):")
        for s in sections:
            m, sec = divmod(s["start"], 60)
            print(f"  [{s['display_label']}] {int(m)}:{sec:02d}")

    return sections if len(sections) >= 3 else []


def _classify_by_repetition(lyrics: list, duration: float) -> list:
    """Build song structure from lyric repetition patterns.

    Finds chorus sections by detecting clusters of repeated lyric lines.
    More reliable than the 2B LLM for verse/chorus identification.

    Returns list of dicts [{label, display_label, start}, ...] or empty list.
    """
    import re as _re

    def _norm(t: str) -> str:
        return _re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()

    entries = []
    counts: dict = {}
    for lyr in lyrics:
        text = lyr.get("text", "").strip()
        if not text:
            continue
        key = _norm(text)
        start = float(lyr.get("start", 0))
        if len(key) > 5:
            counts[key] = counts.get(key, 0) + 1
        entries.append({"start": start, "key": key})

    if len(entries) < 6:
        return []

    n = len(entries)

    # Mark each line: repeated if substantial and appears 2+ times
    for e in entries:
        e["rep"] = len(e["key"]) > 5 and counts.get(e["key"], 0) >= 2

    # Chorus mask: 5-line sliding window, chorus zone if >= 3 repeats
    chorus_mask = []
    for i in range(n):
        window = entries[max(0, i - 2):min(n, i + 3)]
        chorus_mask.append(sum(1 for w in window if w["rep"]) >= 3)

    # Extract contiguous chorus regions
    regions = []
    rstart = None
    for i, c in enumerate(chorus_mask):
        if c and rstart is None:
            rstart = i
        elif not c and rstart is not None:
            regions.append((rstart, i - 1))
            rstart = None
    if rstart is not None:
        regions.append((rstart, n - 1))

    if not regions:
        return []

    print(f"[Repetition] Detected {len(regions)} chorus region(s):")
    for cs, ce in regions:
        print(f"  {entries[cs]['start']:.0f}s - {entries[ce]['start']:.0f}s")

    # --- Build section list ---
    sections = []
    verse_num = 0

    first_chorus_time = entries[regions[0][0]]["start"]

    # Intro: look for a gap before substantial lyrics start
    first_substantial = next((e for e in entries if len(e["key"]) > 10), None)
    intro_end = first_substantial["start"] if first_substantial else 0

    if intro_end > 3:
        sections.append({"label": "intro", "display_label": "Intro", "start": 0})

    # Verse before first chorus
    if first_chorus_time > (intro_end + 5):
        verse_num += 1
        sections.append({
            "label": "verse", "display_label": f"Verse {verse_num}",
            "start": int(intro_end),
        })

    # Choruses and inter-chorus verses
    for i, (cs, ce) in enumerate(regions):
        sections.append({
            "label": "chorus", "display_label": "Chorus",
            "start": int(entries[cs]["start"]),
        })

        if i + 1 < len(regions):
            gap_start = ce + 1
            gap_end = regions[i + 1][0]
            if gap_end - gap_start >= 3:
                verse_num += 1
                sections.append({
                    "label": "verse", "display_label": f"Verse {verse_num}",
                    "start": int(entries[gap_start]["start"]),
                })
        else:
            # After last chorus
            if ce + 1 < n:
                post_lines = n - (ce + 1)
                post_time = duration - entries[ce + 1]["start"]
                if post_lines >= 5 and post_time > 15:
                    verse_num += 1
                    sections.append({
                        "label": "verse", "display_label": f"Verse {verse_num}",
                        "start": int(entries[ce + 1]["start"]),
                    })
                elif post_time > 5:
                    sections.append({
                        "label": "outro", "display_label": "Outro",
                        "start": int(entries[ce + 1]["start"]),
                    })

    # Refine with speaker diarization: split long sections at speaker changes
    if len(sections) >= 3:
        sections = _refine_sections_with_speakers(sections, lyrics, duration)

    return sections if len(sections) >= 3 else []


def _map_labels_to_sections(sections: list, structure: list) -> list:
    """Map each audio section to the structure entry containing its midpoint."""
    labels = []
    for sec in sections:
        mid = (sec.get("start", 0) + sec.get("end", 0)) / 2
        best_label = structure[0]["label"]
        for s in structure:
            if s["start"] <= mid:
                best_label = s["label"]
            else:
                break
        labels.append(best_label)
    return labels


def classify_song_sections(
    sections: list,
    lyrics: list,
    duration: float,
) -> dict:
    """Classify song sections using repetition detection, with LLM fallback.

    Primary: programmatic detection of repeated lyric clusters (chorus).
    Fallback: LLM-based classification if no repetition pattern is found.

    Returns:
        Dict with:
          labels: List of label strings, one per audio section
          song_structure: List of dicts [{label, display_label, start}, ...]
    """
    empty_result = {"labels": [], "song_structure": []}
    if not sections:
        return empty_result

    fallback_labels = [s.get("label", "verse") for s in sections]

    if not lyrics:
        return {"labels": fallback_labels, "song_structure": []}

    transcript_text = _format_transcript(lyrics)
    if not transcript_text:
        return {"labels": fallback_labels, "song_structure": []}

    print(f"[Classification] Transcript ({len(transcript_text.splitlines())} lines):\n{transcript_text}")

    # --- Primary: repetition-based classification ---
    rep_structure = _classify_by_repetition(lyrics, duration)
    if rep_structure:
        labels = _map_labels_to_sections(sections, rep_structure)
        print(f"[Classification] Repetition-based structure:")
        for s in rep_structure:
            m, sec = divmod(s["start"], 60)
            print(f"  [{s['display_label']}] {m}:{sec:02d}")
        print(f"[Classification] Mapped to {len(sections)} sections: {labels}")
        return {"labels": labels, "song_structure": rep_structure}

    # --- Secondary: speaker diarization-based classification ---
    spk_structure = _classify_by_speakers(lyrics, duration)
    if spk_structure:
        labels = _map_labels_to_sections(sections, spk_structure)
        print(f"[Classification] Mapped to {len(sections)} sections: {labels}")
        return {"labels": labels, "song_structure": spk_structure}

    # --- Fallback: LLM-based classification ---
    import re

    # Strip [REPEATS] markers — they overwhelm the 2B model
    clean_transcript = transcript_text.replace("  [REPEATS]", "")

    print(f"[LLM] No repetition or speaker pattern found, using LLM classification")

    system_prompt = (
        "You are a music analyst. Given a timestamped song transcript, "
        "identify the song sections.\n"
        "Valid sections: [Intro], [Verse 1], [Verse 2], [Pre-Chorus], "
        "[Chorus], [Bridge], [Outro], [Instrumental].\n"
        "Rules:\n"
        "- Chorus: repeated hook/refrain\n"
        "- Verse: narrative lyrics, different each time\n"
        "- Bridge: contrasting section, usually appears once\n"
        "- Intro/Outro: beginning/end\n"
        "- Instrumental: no lyrics\n\n"
        "Output ONLY section labels with start times:\n"
        "[Intro] 0:00\n[Verse 1] 0:10\n[Chorus] 0:55\n"
        "No lyrics, no explanations."
    )

    user_prompt = (
        f"Song transcript ({duration:.0f}s total):\n\n"
        f"{clean_transcript}\n\n"
        f"Song sections:"
    )

    raw = generate(
        prompt=user_prompt,
        system_prompt=system_prompt,
        max_new_tokens=400,
        temperature=0.2,
    )

    print(f"[LLM] Raw classification output:\n{raw}")

    llm_sections = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        match = re.match(r"\[([^\]]+)\]\s*(\d+):(\d+)", line)
        if match:
            label = _normalize_label(match.group(1))
            start_time = int(match.group(2)) * 60 + int(match.group(3))
            llm_sections.append({
                "label": label,
                "display_label": match.group(1).strip(),
                "start": start_time,
            })

    if not llm_sections:
        print("[LLM] Could not parse classification output, using heuristic")
        return {"labels": fallback_labels, "song_structure": []}

    llm_sections = _deloop_sections(llm_sections)

    labels = _map_labels_to_sections(sections, llm_sections)

    print(f"[LLM] Structure: "
          + ", ".join(f"[{s['display_label']}] {s['start']//60}:{s['start']%60:02d}" for s in llm_sections))
    print(f"[LLM] Mapped to {len(sections)} sections: {labels}")

    song_structure = [
        {"label": s["label"], "display_label": s["display_label"], "start": s["start"]}
        for s in llm_sections
    ]

    return {"labels": labels[:len(sections)], "song_structure": song_structure}


# ---------------------------------------------------------------------------
# Unified per-clip video + image prompt planning
# ---------------------------------------------------------------------------

def _parse_performer_map(scene_description: str) -> dict:
    """Extract section→performer mapping from scene description.

    Looks for patterns like "man raps the verses", "woman sings chorus",
    "he performs the bridge", etc. Returns e.g. {"verse": "man", "chorus": "woman"}.
    """
    import re
    mapping = {}
    scene_lower = scene_description.lower()

    # Patterns: "<person> <verb> <section>" or "<section> by <person>"
    _PERSONS = r"(man|woman|guy|girl|boy|he|she|male|female|rapper|singer)"
    _SECTIONS = r"(verse|chorus|bridge|intro|outro|hook)"
    _VERBS = r"(?:raps?|sings?|signs?|performs?|does|delivers?|handles?)"

    # "man raps the verses"
    for m in re.finditer(
        _PERSONS + r"\s+" + _VERBS + r"\s+(?:the\s+)?" + _SECTIONS + r"s?",
        scene_lower,
    ):
        person, section = m.group(1), m.group(2)
        mapping[section] = person

    # "chorus by the woman"
    for m in re.finditer(
        _SECTIONS + r"s?\s+(?:are |is )?(?:by |from )(?:the\s+)?" + _PERSONS,
        scene_lower,
    ):
        section, person = m.group(1), m.group(2)
        mapping[section] = person

    # Normalize pronouns to gendered nouns
    _PRONOUN_MAP = {
        "he": "man", "she": "woman", "guy": "man", "girl": "woman",
        "boy": "man", "male": "man", "female": "woman",
        "rapper": "man", "singer": "woman",
    }
    return {k: _PRONOUN_MAP.get(v, v) for k, v in mapping.items()}


def _dominant_speaker(lyrics: list, start: float, end: float) -> Optional[str]:
    """Find the speaker with the most lines in a time range."""
    if not lyrics:
        return None
    counts: dict = {}
    for l in lyrics:
        if l["start"] < end and l["end"] > start and l.get("speaker"):
            s = l["speaker"]
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return None
    return max(counts, key=counts.get)


def _build_clip_description_v2(
    clip: dict, index: int, lyrics: Optional[list] = None,
    performer_map: Optional[dict] = None,
    speaker_names: Optional[dict] = None,
    speaker_roles: Optional[dict] = None,
    *, use_lyrics_context: bool = True,
) -> str:
    """Build a clip description with lyrics context and performer info.

    Uses diarization speaker tags (if available) to tell the LLM exactly
    who to show. Falls back to section-based performer_map otherwise.
    Camera/shot choices are left to the LLM's creative judgment.
    """
    start = clip.get("start", 0)
    end = clip.get("end", 0)
    section = clip.get("section_label", "verse")
    beat_count = clip.get("beat_count", 16)

    # Gather overlapping lyrics
    lyrics_snippet = ""
    if lyrics:
        matching = [l["text"] for l in lyrics if l["start"] < end and l["end"] > start]
        if matching:
            lyrics_snippet = " ".join(matching)

    # Identify who is performing in this clip
    speaker = _dominant_speaker(lyrics, start, end) if lyrics else None
    role = ""
    if speaker and speaker_roles:
        role = speaker_roles.get(speaker, "")

    vocal_info = (
        f'lyrics: "{lyrics_snippet}"' if use_lyrics_context and lyrics_snippet
        else "source vocals present (timing only)" if lyrics_snippet
        else "instrumental"
    )

    # Performer hint: prefer diarization speaker, fall back to section performer_map
    performer_hint = ""
    if speaker and speaker_names and speaker in speaker_names:
        name = speaker_names[speaker]
        role_suffix = f" ({role})" if role else ""
        performer_hint = f" Performer: the {name}{role_suffix}."
    elif performer_map and section in performer_map:
        performer_hint = f" Performer: the {performer_map[section]}."

    return (
        f"Clip {index + 1}: {section}, {beat_count} beats, {vocal_info}.{performer_hint}"
    )


def _build_fallback_prompt(
    clip: dict, index: int, section: str,
    lyrics: Optional[list] = None,
    speaker_names: Optional[dict] = None,
    prompt_type: str = "image",
    *, use_lyrics_context: bool = True,
) -> str:
    """Build a clip-specific fallback prompt when LLM parsing fails."""
    start = clip.get("start", 0)
    end = clip.get("end", 0)

    # Get performer name for this clip
    performer = ""
    if lyrics and speaker_names:
        speaker = _dominant_speaker(lyrics, start, end)
        if speaker and speaker in speaker_names:
            performer = speaker_names[speaker]

    # Get a lyrics snippet for context
    snippet = ""
    if lyrics and use_lyrics_context:
        matching = [l["text"] for l in lyrics if l["start"] < end and l["end"] > start]
        if matching:
            snippet = " ".join(matching[:2])

    if prompt_type == "video":
        parts = []
        if performer:
            parts.append(f"{performer} performing")
        parts.append(f"{section} section")
        if snippet:
            parts.append(f"matching lyrics about: {snippet[:60]}")
        return ", ".join(parts)
    else:
        parts = []
        if performer:
            parts.append(performer)
        parts.append(f"{section} scene")
        if snippet:
            parts.append(f"inspired by: {snippet[:60]}")
        return ", ".join(parts)


def plan_clip_prompts_and_images(
    clips: list,
    scene_description: str,
    lyrics: Optional[list] = None,
    bpm: float = 120.0,
    max_new_tokens: int = 512,
    reference_image_path: Optional[str] = None,
    speaker_mappings: Optional[dict] = None,
    prompt_type: str = "both",
    existing_image_prompts: Optional[list] = None,
    use_lyrics_context: bool = False,
) -> list:
    """Generate per-clip prompts.  Supports three modes via *prompt_type*:

    - ``"image"`` — generate only starting-frame (image) descriptions.
    - ``"video"`` — generate only video-motion prompts (may use *existing_image_prompts* as context).
    - ``"both"``  — legacy mode, generates V + I in one pass.

    Returns:
        ``prompt_type="image"``  → ``[{"image_prompt": str}, ...]``
        ``prompt_type="video"``  → ``[{"video_prompt": str}, ...]``
        ``prompt_type="both"``   → ``[{"video_prompt": str, "image_prompt": str}, ...]``
    """
    if not clips:
        return []

    from services.director.lyrics_context import lyrics_context_enabled, lyric_visual_policy
    use_lyrics_context = lyrics_context_enabled(use_lyrics_context)

    import re

    BATCH_SIZE = 100  # Process all clips at once so the LLM sees the full song arc
    all_plans: list = []
    performer_map = _parse_performer_map(scene_description)
    if performer_map:
        print(f"[LLM] Performer map from scene: {performer_map}")

    # Build speaker→name and speaker→role mappings.
    # Prefer explicit UI mappings; fall back to auto-detection via repeat ratio.
    speaker_names: dict = {}
    speaker_roles: dict = {}

    if speaker_mappings:
        # User provided explicit mappings from the UI
        for spk_id, info in speaker_mappings.items():
            if info.get("name"):
                speaker_names[spk_id] = info["name"]
            if info.get("role"):
                speaker_roles[spk_id] = info["role"]
        print(f"[LLM] Speaker mappings from UI: {speaker_names} roles={speaker_roles}")

    elif lyrics and any(l.get("speaker") for l in lyrics):
        # Auto-detect: identify chorus vs verse speaker by repeat ratio
        import re as _re
        def _norm(t): return _re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()
        norm_counts: dict = {}
        for l in lyrics:
            key = _norm(l.get("text", ""))
            if key and len(key) > 5:
                norm_counts[key] = norm_counts.get(key, 0) + 1

        speaker_repeat: dict = {}  # speaker → [repeating_lines, total_lines]
        for l in lyrics:
            s = l.get("speaker")
            if not s:
                continue
            key = _norm(l.get("text", ""))
            if len(key) <= 5:
                continue
            if s not in speaker_repeat:
                speaker_repeat[s] = [0, 0]
            speaker_repeat[s][1] += 1
            if norm_counts.get(key, 0) >= 2:
                speaker_repeat[s][0] += 1

        if len(speaker_repeat) >= 2:
            ranked = sorted(speaker_repeat.items(),
                            key=lambda x: x[1][0] / max(x[1][1], 1), reverse=True)
            chorus_speaker = ranked[0][0]
            verse_speaker = ranked[-1][0]

            chorus_name = performer_map.get("chorus", "woman")
            verse_name = performer_map.get("verse", "man")

            speaker_names[chorus_speaker] = chorus_name
            speaker_names[verse_speaker] = verse_name

            print(f"[LLM] Speaker mapping (auto): {chorus_speaker}→{chorus_name} (chorus), "
                  f"{verse_speaker}→{verse_name} (verse)")
        elif len(speaker_repeat) == 1:
            only_speaker = list(speaker_repeat.keys())[0]
            speaker_names[only_speaker] = performer_map.get("verse", "performer")
            print(f"[LLM] Single speaker: {only_speaker}")


    has_image = reference_image_path and os.path.isfile(reference_image_path)

    # ── Load LLM guides ──────────────────────────────────────────────
    guides_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_guides")
    def _load_guide(filename):
        p = os.path.join(guides_dir, filename)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                content = f.read().strip()
            print(f"[LLM] Loaded guide: {filename} ({len(content)} chars)")
            return content
        return ""

    video_guide = _load_guide("LTX-2_PROMPTING_GUIDE_Embedded_Audio.MD")
    image_guide = _load_guide("QWEN IMAGE EDIT PROMPTING GUIDE.md")

    guide_sections = ""
    if video_guide and prompt_type in ("video", "both"):
        guide_sections += (
            "\n\nVIDEO PROMPTING GUIDE — follow this when writing video prompts:\n"
            "---\n"
            f"{video_guide}\n"
            "---\n"
        )
    # NOTE: The Qwen image edit guide is NOT included here — it was designed for
    # direct user prompting (single edits) and its examples ("Edit the provided image",
    # "Preserve identity") actively conflict with Director mode requirements.
    # The system prompt instructions above are sufficient for Director image prompts.

    # ── Build system prompt per prompt_type ──────────────────────────
    photo_line = (
        "You are given a REFERENCE IMAGE — use it to identify the people, "
        "their clothing, and the setting.\n"
    ) if has_image else ""
    from services.image_prompt_style import IMAGE_STYLE_GUIDANCE

    photo_line += IMAGE_STYLE_GUIDANCE + "\n"

    char_rule = (
        "- NEVER use character names in image OR video prompts — neither the image "
        "editor nor the video model can identify people by name. Instead, describe "
        "each person by their VISIBLE appearance: clothing, hair, position in frame, "
        "based on what you visually see in the attached reference image. For example, "
        "write 'the woman in the white lab coat' instead of a character name.\n"
        "- Character names ARE only allowed in spoken dialogue in the video prompt.\n"
        "- Describe people using what you SEE in the image + Scene description."
    ) if has_image else (
        "- NEVER use character names in image OR video prompts. Instead, describe each "
        "person by their visual appearance: clothing, hair color, position.\n"
        "- Character names ARE only allowed in spoken dialogue in the video prompt.\n"
        "- ONLY use characters and clothing described in the Scene."
    )

    # Shared rules for all music video modes
    shared_rules = (
        "- Use the Scene Concept as your PRIMARY guide for locations, outfits, "
        "props, and activities.\n"
        "- LOCATIONS ARE BINDING: if the Scene Concept names a specific location "
        "or setting, EVERY clip stays in that location unless the Scene Concept "
        "itself calls for a move. Do NOT invent new locations for visual variety — "
        "vary the camera angle, framing, distance, and lighting instead.\n"
        "- Do NOT add subjects, creatures, or objects the Scene Concept and "
        "reference images don't contain. Any examples in these instructions "
        "show FORMAT only — never copy their content into prompts.\n"
        "- Use the lyrics to inspire mood and visual metaphors, NOT literal text.\n"
        "- If a clip says 'Performer:', that person must appear.\n"
        f"{char_rule}\n"
        "- Do NOT put lyrics or spoken words in prompts.\n"
        "- CRITICAL: Each image and video prompt is generated INDEPENDENTLY with "
        "NO context from other clips. The image generator does NOT know who any "
        "character is. Every prompt must be FULLY SELF-CONTAINED — "
        "re-describe each character's clothing, hair, and appearance, plus the "
        "setting, lighting, and atmosphere in EVERY prompt. Never assume the "
        "generator 'remembers' anything from prior clips.\n"
    )

    if prompt_type == "image":
        if has_image:
            system_prompt = (
                f"You are a creative music video scene designer.\n{photo_line}\n"
                "Each clip's image prompt EDITS the reference image to create a visually "
                "distinct starting frame. Think like a cinematographer choosing each shot — "
                "vary camera angle, framing, or lighting when it serves the scene, but "
                "maintain continuity when that makes more sense.\n\n"
                "Focus your prompt on WHAT TO CHANGE — new camera angles, different framing, "
                "new settings, repositioned characters, lighting shifts. You do NOT need to "
                "re-describe things that stay the same as the reference image.\n\n"
                "WHEN TO DESCRIBE CHARACTERS: When you change the setting to a new location, "
                "re-describe characters by clothing/appearance so the editor knows who to place. "
                "When the setting stays the same, you only need to describe characters whose "
                "position changes.\n\n"
                "GOOD: 'change to a dramatic close-up of the woman in the red dress, soft backlight, shallow depth of field'\n"
                "GOOD: 'change the setting to a neon-lit club, the woman in the red dress stands center stage under purple lights'\n"
                "GOOD: 'change to an over-the-shoulder shot from behind the man in the dark jacket, looking at the stage'\n"
                "BAD: 'Edit the provided image. Show Sarah dancing. Preserve character identity.' — uses name, meta-instructions\n"
                "BAD: re-describing the entire reference image when nothing changed\n\n"
                "RULES:\n"
                f"{shared_rules}"
                "- Use a mix of shot types (close-ups, wide shots, over-shoulder, etc.) "
                "where appropriate — but continuity between consecutive clips is fine when it fits.\n"
                "- The PERFORMER IS the person/character in the reference image. Anchor them "
                "explicitly in EVERY prompt ('the [descriptor] from the reference image') — "
                "describing them loosely as a new character makes the image model invent a "
                "different-looking one.\n"
                "- Keep the opening frame in the requested medium. Retain requested "
                "motion lines, blur or other visual effects without narrating later transitions.\n"
                "- Focus on WHAT TO CHANGE from the reference. Do not re-describe things that stay the same.\n"
                "- Do NOT start with 'Edit the provided image' — just describe the changes.\n"
                "- Do NOT use preservation meta-language ('preserve', 'maintain', 'keep unchanged').\n"
                f"{guide_sections}\n"
                "Format: numbered list. '1. prompt' then '2. prompt' etc. Output ONLY numbered prompts."
            )
        else:
            system_prompt = (
                "You are a creative music video scene designer.\n\n"
                "For each clip, write a SCENE DESCRIPTION — describe the starting frame: "
                "where the characters are, what they are doing, the setting, lighting, "
                "mood, and composition. Be vivid and specific.\n\n"
                "RULES:\n"
                f"{shared_rules}"
                "- Vary shots creatively — mix close-ups, wide shots, different angles.\n"
                "- Consecutive clips should feel visually DIFFERENT.\n"
                "- Instrumental clips can use establishing shots, environment details, "
                "or abstract visuals.\n"
                f"{guide_sections}\n"
                "Format: numbered list. '1. prompt' then '2. prompt' etc. Output ONLY numbered prompts."
            )
    elif prompt_type == "video":
        system_prompt = (
            "You write video motion prompts for music video clips.\n"
            "Each clip is a SINGLE CONTINUOUS SHOT — one unbroken camera take with "
            "no cuts or edits. Write a flowing paragraph describing WHO is on screen, "
            "WHAT they are doing, the SETTING with lighting and atmosphere, and how "
            "the CAMERA moves during this one take.\n\n"
            "RULES:\n"
            "- NEVER say 'montage', 'quick cuts', 'cut to', 'series of shots', or "
            "'multiple angles' — these are impossible in a single take.\n"
            f"{shared_rules}"
            "- Include specific camera movement (slow dolly in, tracking shot, "
            "orbit, pan, handheld follow).\n"
            "- Describe character action, body language, and energy matching the "
            "music's mood for that section.\n"
            "- CRITICAL: Each video prompt is generated INDEPENDENTLY — the video "
            "model has NO memory of previous clips and does NOT know who any character "
            "is. You MUST re-describe every character's clothing, hair, and appearance "
            "in EVERY video prompt, even if you described them in the previous prompt.\n"
            "- For performance clips: describe how the performer moves, gestures, "
            "and engages with the camera.\n"
            "- For instrumental/atmospheric clips: focus on environment, lighting "
            "shifts, textures, and cinematic camera moves.\n"
            f"{guide_sections}\n"
            "Format: numbered list. '1. prompt' then '2. prompt' etc. Output ONLY numbered prompts."
        )
    else:
        # Combined "both" mode — LLM has full creative control
        image_instruction = (
            "- I (image edit): EDITS the reference image to create the OPENING INSTANT before later video transitions. "
            "Show the INITIAL STATE: if clothing will be removed, it's still on; if someone enters, "
            "show the room without them. Focus on WHAT TO CHANGE from reference. "
            "Describe the opening-frame pose and scene state. "
            "Keep later transitions in the video prompt. "
            "Preserve the requested medium and any deliberate visual effects in that still frame. "
            "Anchor the performer as 'the [descriptor] from the reference image'. "
            "NEVER use names. Later transitions belong in V; I may show action already underway at the opening instant.\n"
        ) if has_image else (
            "- I (image): the OPENING INSTANT before later video transitions — a single still frame in the requested medium. "
            "Show the INITIAL STATE: if clothing will be removed, it's still on; if someone enters, "
            "the room is empty. Describe the opening-frame pose and scene state. "
            "Keep later transitions in the video prompt. "
            "Characters (by appearance, not name), positions, setting, lighting, mood.\n"
        )
        system_prompt = (
            f"You are a music video director.\n{photo_line}\n"
            "The user gives you a SCENE CONCEPT describing the overall vibe, locations, "
            "outfits, and activities. Your job is to bring THIS CONCEPT to life across "
            "all the clips.\n\n"
            "PROMPT TYPES:\n"
            "- V (video): a SINGLE CONTINUOUS SHOT — this is where ALL motion, action, "
            "dancing, gestures, and camera movement happen. Describe who is on screen (by "
            "clothing/appearance — re-describe in EVERY prompt), what they DO, setting "
            "with lighting, and camera movement. NEVER say 'montage', 'quick cuts', "
            "'cut to', or 'series of shots'. Character names ARE only allowed in spoken dialogue.\n"
            f"{image_instruction}"
            "- I prompts describe ONE SINGLE STATIC IMAGE — the starting frame that the "
            "video animates FROM. Do not narrate later transitions here. Just a frozen "
            "establishing shot: where everyone is, what the setting looks like.\n\n"
            "CREATIVE DIRECTION:\n"
            f"{shared_rules}"
            "- YOU choose camera angles, movements, and shot composition.\n"
            "- Vary shots creatively — mix close-ups, wide shots, tracking shots, etc.\n"
            "- Consecutive clips should feel visually DIFFERENT.\n"
            "- Instrumental clips can use establishing shots, environment details, "
            "or abstract visuals.\n"
            "- Do NOT start I prompts with 'Edit the provided image'.\n"
            "- Do NOT use meta-language ('preserve', 'maintain', 'keep unchanged') in I prompts.\n"
            "- DO use action verbs in I prompts: 'change', 'make', 'move to', 'add'.\n"
            f"{guide_sections}\n"
            "Format: '1V. prompt' then '1I. prompt'. Output ONLY numbered prompts."
        )

    # Send the reference image with every batch so the LLM can see who's in the scene
    batch_images = [reference_image_path] if has_image else None

    print(f"[LLM] Planning prompts: prompt_type={prompt_type}, {len(clips)} clips")

    for batch_start in range(0, len(clips), BATCH_SIZE):
        batch = clips[batch_start:batch_start + BATCH_SIZE]
        batch_size = len(batch)

        clip_descriptions = []
        for j, clip in enumerate(batch):
            global_idx = batch_start + j
            desc = _build_clip_description_v2(
                clip, global_idx, lyrics, performer_map, speaker_names, speaker_roles,
                use_lyrics_context=use_lyrics_context,
            )
            clip_descriptions.append(desc)

        clips_text = "\n".join(clip_descriptions)

        # Build user prompt with context appropriate to the prompt type
        if prompt_type == "image":
            user_prompt = (
                f"Scene Concept: {scene_description}\n\n"
                f"Clips:\n{clips_text}\n\n"
                f"Design scenes based on the Scene Concept above. "
                f"For each clip, write a detailed, self-contained image prompt "
                f"describing the setting, characters, lighting, and composition. "
                f"Output format: 1. prompt, 2. prompt, etc."
            )
            tokens_for_batch = max(max_new_tokens, batch_size * 200 + 512)
        elif prompt_type == "video":
            # Include existing image prompts as context so video prompts are consistent
            context_lines = ""
            if existing_image_prompts:
                img_context = []
                for j in range(batch_size):
                    global_idx = batch_start + j
                    if global_idx < len(existing_image_prompts):
                        ip = existing_image_prompts[global_idx]
                        img_context.append(f"Clip {global_idx + 1} starts as: {ip}")
                if img_context:
                    context_lines = "\nStarting frames:\n" + "\n".join(img_context) + "\n"

            user_prompt = (
                f"Scene Concept: {scene_description}\n{context_lines}\n"
                f"Clips:\n{clips_text}\n\n"
                f"Write a flowing video prompt paragraph for each clip. "
                f"Each prompt should describe the full scene: setting, lighting, "
                f"character action, and camera movement. "
                f"Output format: 1. prompt, 2. prompt, etc."
            )
            tokens_for_batch = max(max_new_tokens, batch_size * 200 + 1024)
        else:
            user_prompt = (
                f"Scene Concept: {scene_description}\n\n"
                f"Clips:\n{clips_text}\n\n"
                f"Direct a music video based on the Scene Concept above. "
                f"Write detailed V and I prompts for each clip. "
                f"Output format: 1V. ... then 1I. ... for each clip."
            )
            tokens_for_batch = max(max_new_tokens, batch_size * 300 + 1024)

        # Add thinking budget so reasoning tokens don't eat into the content budget
        thinking_budget = 8192

        print(f"[LLM] --- Batch clips {batch_start + 1}-{batch_start + batch_size} ({prompt_type}) ---")
        print(f"[LLM] Token budget: {tokens_for_batch} content + {thinking_budget} thinking")
        print(f"[LLM] User prompt:\n{user_prompt}")

        raw = generate(
            prompt=user_prompt,
            system_prompt=system_prompt + "\n\n" + lyric_visual_policy(use_lyrics_context),
            max_new_tokens=tokens_for_batch,
            temperature=0.8,
            image_paths=batch_images,
            thinking_budget=thinking_budget,
        )

        print(f"[LLM] Output:\n{raw}")

        if prompt_type in ("image", "video"):
            # Parse simple numbered list: "1. prompt" or "1) prompt"
            prompts_list: list = []
            for line in raw.split("\n"):
                line = line.strip()
                if not line:
                    continue
                cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
                if cleaned and len(cleaned) > 5:
                    prompts_list.append(cleaned)

            key = "image_prompt" if prompt_type == "image" else "video_prompt"
            if len(prompts_list) < batch_size:
                print(f"[LLM] WARNING: Parsed {len(prompts_list)} prompts but need {batch_size} — using fallback for remaining clips")
            for k in range(batch_size):
                global_idx = batch_start + k
                clip = clips[global_idx] if global_idx < len(clips) else {}
                section = clip.get("section_label", "verse")
                if k < len(prompts_list):
                    p = prompts_list[k]
                else:
                    # Build a clip-specific fallback from clip context
                    p = _build_fallback_prompt(clip, global_idx, section, lyrics, speaker_names, prompt_type,
                                               use_lyrics_context=use_lyrics_context)
                all_plans.append({key: p})

        else:
            # Parse V/I pairs (legacy "both" mode)
            video_prompts: list = []
            image_prompts: list = []
            for line in raw.split("\n"):
                line = line.strip()
                if not line:
                    continue
                v_match = re.match(r"^\d+\s*V[\.\)]\s*(.*)", line, re.IGNORECASE)
                i_match = re.match(r"^\d+\s*I[\.\)]\s*(.*)", line, re.IGNORECASE)
                if v_match and v_match.group(1).strip():
                    video_prompts.append(v_match.group(1).strip())
                elif i_match and i_match.group(1).strip():
                    image_prompts.append(i_match.group(1).strip())
                else:
                    cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
                    if cleaned and len(cleaned) > 10:
                        video_prompts.append(cleaned)

            for k in range(batch_size):
                global_idx = batch_start + k
                clip = clips[global_idx] if global_idx < len(clips) else {}
                section = clip.get("section_label", "verse")

                vp = video_prompts[k] if k < len(video_prompts) else (
                    _build_fallback_prompt(clip, global_idx, section, lyrics, speaker_names, "video",
                                           use_lyrics_context=use_lyrics_context)
                )
                ip = image_prompts[k] if k < len(image_prompts) else (
                    _build_fallback_prompt(clip, global_idx, section, lyrics, speaker_names, "image",
                                           use_lyrics_context=use_lyrics_context)
                )
                all_plans.append({"video_prompt": vp, "image_prompt": ip})

        print(f"[LLM] Planned {prompt_type} prompts for clips {batch_start + 1}-{batch_start + batch_size}")

    return all_plans[:len(clips)]


# ---------------------------------------------------------------------------
# Short Film: cinematic prompt generation
# ---------------------------------------------------------------------------


def _build_short_film_clip_description(
    clip: dict,
    index: int,
    lyrics: Optional[list] = None,
    speaker_names: Optional[dict] = None,
    characters: Optional[list] = None,
) -> str:
    """Build a clip description for short film mode.

    Focuses on dialogue content and character presence rather than
    musical concepts like beats and sections.
    """
    start = clip.get("start", 0)
    end = clip.get("end", 0)
    duration = end - start

    # Gather dialogue lines in this clip
    dialogue_lines = clip.get("dialogue_lines", [])
    if not dialogue_lines and lyrics:
        dialogue_lines = [
            l["text"] for l in lyrics
            if l["start"] < end and l["end"] > start
        ]

    # Identify speakers in this clip
    speakers_in_clip: list = []
    if lyrics:
        seen = set()
        for l in sorted(lyrics, key=lambda x: x.get("start", 0)):
            if l["start"] < end and l["end"] > start:
                spk = l.get("speaker")
                if spk and spk not in seen:
                    seen.add(spk)
                    name = speaker_names.get(spk, spk) if speaker_names else spk
                    speakers_in_clip.append(name)

    # Build character info
    char_info = ""
    if characters:
        char_names = [c.get("name", "") for c in characters if c.get("name")]
        if char_names:
            char_info = f" Characters: {', '.join(char_names)}."

    if speakers_in_clip:
        char_info = f" On screen: {', '.join(speakers_in_clip)}."

    # Build dialogue snippet
    dialogue_text = ""
    if dialogue_lines:
        snippet = " / ".join(dialogue_lines[:4])
        if len(snippet) > 200:
            snippet = snippet[:200] + "..."
        dialogue_text = f' Dialogue: "{snippet}"'

    scene_label = clip.get("section_label", "scene")
    return (
        f"Shot {index + 1}: {scene_label}, {duration:.1f}s.{char_info}{dialogue_text}"
    )


def plan_short_film_prompts(
    clips: list,
    scene_description: str,
    lyrics: Optional[list] = None,
    max_new_tokens: int = 512,
    reference_image_path: Optional[str] = None,
    speaker_mappings: Optional[dict] = None,
    characters: Optional[list] = None,
    prompt_type: str = "both",
    existing_image_prompts: Optional[list] = None,
) -> list:
    """Generate per-clip prompts for short film mode.

    Similar to ``plan_clip_prompts_and_images`` but uses cinematic/narrative
    system prompts instead of music video prompts. Focuses on dialogue,
    character acting, and cinematic camera work.

    Returns same format as plan_clip_prompts_and_images.
    """
    if not clips:
        return []

    import re

    all_plans: list = []

    # Build speaker name map
    speaker_names: dict = {}
    if speaker_mappings:
        for spk_id, info in speaker_mappings.items():
            if info.get("name"):
                speaker_names[spk_id] = info["name"]

    has_image = reference_image_path and os.path.isfile(reference_image_path)

    # ── Character context for system prompt ──────────────────────
    char_context = ""
    if characters:
        char_lines = []
        for c in characters:
            name = c.get("name", "")
            desc = c.get("description", "")
            if name:
                char_lines.append(f"  - {name}" + (f": {desc}" if desc else ""))
        if char_lines:
            char_context = "Characters:\n" + "\n".join(char_lines) + "\n\n"

    # ── Build system prompt ──────────────────────────────────────
    photo_line = (
        "You are given a REFERENCE IMAGE showing the characters. "
        "Use it to identify the people, their appearance, clothing, and setting.\n"
    ) if has_image else ""
    from services.image_prompt_style import IMAGE_STYLE_GUIDANCE

    photo_line += IMAGE_STYLE_GUIDANCE + "\n"

    char_rule = (
        "- NEVER use character names in image OR video prompts — neither the image "
        "editor nor the video model can identify people by name. Instead, describe "
        "each person by their VISIBLE appearance: clothing, hair, position in frame, "
        "based on what you visually see in the attached reference image. For example, "
        "write 'the woman in the white lab coat' instead of 'Dr Ava', or "
        "'the man in the blue shirt' instead of 'Mr Johnson'.\n"
        "- Character names ARE only allowed in spoken dialogue in the video prompt.\n"
        "- Describe characters using what you SEE in the image + the character descriptions."
    ) if has_image else (
        "- NEVER use character names in image OR video prompts. Instead, describe each "
        "person by their visual appearance: clothing, hair color, position. "
        "For example, 'the tall woman in the red dress' not 'Sarah'.\n"
        "- Character names ARE only allowed in spoken dialogue in the video prompt.\n"
        "- Describe characters using only the character descriptions provided."
    )

    if prompt_type == "image":
        if has_image:
            system_prompt = (
                f"You are a cinematic scene designer for a short film.\n{photo_line}\n"
                f"{char_context}"
                "Each shot's image prompt EDITS the reference image to create a starting "
                "frame. Think like a cinematographer — vary camera angle, framing, or lighting "
                "when it serves the scene, but maintain continuity when that makes more sense.\n\n"
                "Focus your prompt on WHAT TO CHANGE — new camera angles, different framing, "
                "new settings, repositioned characters, lighting shifts. You do NOT need to "
                "re-describe things that stay the same as the reference image.\n\n"
                "WHEN TO DESCRIBE CHARACTERS: When you change the setting to a new location, "
                "re-describe characters by clothing/appearance so the editor knows who to place. "
                "When the setting stays the same, you only need to describe characters whose "
                "position changes.\n\n"
                "GOOD EXAMPLES:\n"
                "- 'change to a dramatic close-up of the woman in the white coat, soft backlight from the window'\n"
                "- 'change the setting to a dark alley with rain. The woman in the white coat stands against a wall.'\n"
                "- 'change to an over-the-shoulder shot from behind the man, looking across the room'\n\n"
                "BAD EXAMPLES (never write prompts like this):\n"
                "- 'change to a bright living room. Woman in pink sits on couch. Man sits next to her.' — re-describes what's already in the reference image\n"
                "- 'Edit the provided image. Show Dr Ava standing.' — uses name, meta-instruction\n\n"
                "RULES:\n"
                "- Use a mix of shot types (close-ups, wide shots, over-shoulder, etc.) where "
                "appropriate — but continuity between consecutive scenes is fine when it fits.\n"
                "- Focus on WHAT TO CHANGE from the reference. Do not re-describe things that stay the same.\n"
                "- When setting changes to a new location, describe the new setting AND re-describe characters by appearance.\n"
                "- Stay faithful to each scene's scripted location — do NOT relocate a scene or invent new places for visual variety.\n"
                "- Match the mood and tone of the dialogue for that scene.\n"
                f"{char_rule}\n"
                "- Do NOT start with 'Edit the provided image'.\n"
                "- Do NOT use preservation meta-language ('preserve', 'maintain', 'keep unchanged').\n"
                "- Do NOT describe actions or motion — that belongs in video prompts.\n"
                "- Keep each prompt under 40 words.\n\n"
                "Format: numbered list. '1. prompt' then '2. prompt' etc. Output ONLY numbered prompts."
            )
        else:
            system_prompt = (
                f"You are a cinematic scene designer for a short film.\n\n"
                f"{char_context}"
                "For each shot, write a SCENE DESCRIPTION — where the characters are, "
                "what they are doing, their expressions, the lighting and mood.\n\n"
                "RULES:\n"
                "- Match the mood and tone of the dialogue.\n"
                "- Use cinematic composition — think about framing, depth, lighting.\n"
                f"{char_rule}\n"
                "- Keep each prompt under 25 words.\n\n"
                "Format: numbered list. '1. prompt' then '2. prompt' etc. Output ONLY numbered prompts."
            )
    elif prompt_type == "video":
        system_prompt = (
            f"You write short video motion prompts for a short film.\n"
            f"{char_context}"
            "Each shot is a SINGLE CONTINUOUS TAKE — one unbroken camera move "
            "with no cuts or edits. Describe WHO is on screen (by clothing and "
            "appearance, NOT by name), WHAT they are doing "
            "(gestures, expressions, body language), the SETTING, and how the "
            "CAMERA moves during this one take.\n\n"
            "RULES:\n"
            "- NEVER say 'montage', 'quick cuts', 'cut to', 'series of shots', "
            "or 'multiple angles' — these are impossible in a single take.\n"
            "- NEVER use character names — describe people by clothing/appearance only. "
            "Character names ARE only allowed in spoken dialogue.\n"
            "- CRITICAL: Each video prompt is generated INDEPENDENTLY — the video "
            "model has NO memory of previous scenes and does NOT know who any character "
            "is. You MUST re-describe every character's clothing, hair, and appearance "
            "in EVERY video prompt.\n"
            "- Focus on acting, body language, and emotional expression.\n"
            "- Match camera complexity to the content. For someone talking to camera "
            "or a simple conversation, use steady framing with minimal movement. "
            "For dramatic or action scenes, use expressive camera work "
            "(push in, dolly, tracking, pan, orbit).\n"
            "- Match the camera style to the emotional tone of the dialogue.\n"
            "- Keep each prompt under 25 words.\n\n"
            "Examples: 'The man in the dark suit slowly stands, camera pushes in on his face as he slams the table.' / "
            "'The blonde woman in the red blouse whispers across the table, camera drifts to a close-up of her trembling hands.' / "
            "'Medium shot, the woman in the gray sweater speaks calmly to camera, soft natural light, steady framing.'\n\n"
            "Format: numbered list. '1. prompt' then '2. prompt' etc. Output ONLY numbered prompts."
        )
    else:
        # Combined "both" mode
        image_instruction = (
            "- I (image edit): EDITS the reference image to create the OPENING INSTANT before later video transitions. "
            "Show the INITIAL STATE: if clothing will be removed, it's still on; if someone enters, "
            "show the room without them. Focus on WHAT TO CHANGE from reference. "
            "Describe the opening-frame pose and scene state. "
            "Keep later transitions in the video prompt. "
            "Preserve the requested medium and any deliberate visual effects in that still frame. "
            "Anchor the performer as 'the [descriptor] from the reference image'. "
            "NEVER use names. Later transitions belong in V; I may show action already underway at the opening instant.\n"
        ) if has_image else (
            "- I (image): the OPENING INSTANT before later video transitions — a single still frame in the requested medium. "
            "Show the INITIAL STATE: if clothing will be removed, it's still on; if someone enters, "
            "the room is empty. Describe the opening-frame pose and scene state. "
            "Keep later transitions in the video prompt. "
            "Characters (by appearance, not name), positions, setting, lighting, mood.\n"
        )
        system_prompt = (
            f"You are a short film director.\n{photo_line}\n"
            f"{char_context}"
            "The user gives you a STORY CONCEPT describing the setting, characters, "
            "and narrative. Your job is to bring this story to life shot by shot.\n\n"
            "IMPORTANT — understand what each prompt controls:\n"
            "- V (video): a SINGLE CONTINUOUS SHOT with no cuts or edits. This is where "
            "ALL motion, action, gestures, dialogue, and camera movement happen. "
            "Describe who is on screen (by clothing/appearance — re-describe in EVERY "
            "prompt), what they DO during this take, and how the camera moves. "
            "NEVER say 'montage', 'quick cuts', 'cut to', 'series of shots', or "
            "'multiple angles' — these are impossible in a single take. "
            "Character names ARE only allowed in spoken dialogue.\n"
            f"{image_instruction}"
            "- I prompts describe ONE SINGLE STATIC IMAGE — the starting frame that "
            "the video animates FROM. Do not narrate later transitions here. Just a frozen "
            "establishing shot: where everyone is, what the setting looks like.\n\n"
            "CINEMATIC DIRECTION:\n"
            "- Match camera complexity to the content. If someone is speaking directly "
            "to camera or having a simple conversation, use steady framing — a medium "
            "or close-up shot with minimal movement. If the story involves action, "
            "multiple locations, or dramatic reveals, use varied cinematic shots "
            "(over-shoulder, tracking, wide establishing shots, close-ups).\n"
            "- Use the DIALOGUE to inform character emotions and body language.\n"
            "- Use the Story Concept for setting, mood, and visual style.\n"
            "- Think like a cinematographer — lighting, depth of field, composition.\n"
            "- Match camera movement to emotional intensity.\n\n"
            "RULES:\n"
            f"{char_rule}\n"
            "- CRITICAL: Each V and I prompt is generated INDEPENDENTLY — the video/image "
            "model has NO memory of previous scenes and does NOT know who any character "
            "is. You MUST re-describe every character's clothing, hair, and appearance "
            "in EVERY V and I prompt, even if you described them in the previous prompt.\n"
            "- Do NOT put dialogue text or spoken words in I prompts.\n"
            "- Do NOT start I prompts with 'Edit the provided image'.\n"
            "- Do NOT use meta-language ('preserve', 'maintain', 'keep unchanged') in I prompts.\n"
            "- DO use action verbs in I prompts: 'change', 'make', 'move to', 'add'.\n"
            "- Keep each prompt under 40 words.\n\n"
            "Format: '1V. prompt' then '1I. prompt'. Output ONLY numbered prompts."
        )

    batch_images = [reference_image_path] if has_image else None

    print(f"[LLM] Short film prompts: prompt_type={prompt_type}, {len(clips)} clips")

    # Process all clips in one batch for narrative coherence
    clip_descriptions = []
    for j, clip in enumerate(clips):
        desc = _build_short_film_clip_description(
            clip, j, lyrics, speaker_names, characters,
        )
        clip_descriptions.append(desc)

    clips_text = "\n".join(clip_descriptions)
    batch_size = len(clips)

    if prompt_type == "image":
        user_prompt = (
            f"Story Concept: {scene_description}\n\n"
            f"Shots:\n{clips_text}\n\n"
            f"Design each shot's starting frame based on the Story Concept and dialogue context. "
            f"Output format: 1. description, 2. description, etc."
        )
        tokens_for_batch = max(max_new_tokens, batch_size * 80)
    elif prompt_type == "video":
        context_lines = ""
        if existing_image_prompts:
            img_context = [
                f"Shot {i + 1} starts as: {ip}"
                for i, ip in enumerate(existing_image_prompts) if ip
            ]
            if img_context:
                context_lines = "\nStarting frames:\n" + "\n".join(img_context) + "\n"

        user_prompt = (
            f"Story Concept: {scene_description}\n{context_lines}\n"
            f"Shots:\n{clips_text}\n\n"
            f"Write a video prompt for each shot. Focus on character acting, "
            f"body language, and cinematic camera movement. "
            f"Output format: 1. prompt, 2. prompt, etc."
        )
        tokens_for_batch = max(max_new_tokens, batch_size * 80 + 1024)
    else:
        user_prompt = (
            f"Story Concept: {scene_description}\n\n"
            f"Shots:\n{clips_text}\n\n"
            f"Direct this short film scene by scene. "
            f"Write V and I prompts for each shot. "
            f"Output format: 1V. ... then 1I. ... for each shot."
        )
        tokens_for_batch = max(max_new_tokens, batch_size * 150 + 1024)

    thinking_budget = 8192
    print(f"[LLM] Token budget: {tokens_for_batch} content + {thinking_budget} thinking")
    print(f"[LLM] User prompt:\n{user_prompt}")

    raw = generate(
        prompt=user_prompt,
        system_prompt=system_prompt,
        max_new_tokens=tokens_for_batch,
        temperature=0.8,
        image_paths=batch_images,
        thinking_budget=thinking_budget,
    )

    print(f"[LLM] Output:\n{raw}")

    if prompt_type in ("image", "video"):
        prompts_list: list = []
        for line in raw.split("\n"):
            line = line.strip()
            if not line:
                continue
            cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
            if cleaned and len(cleaned) > 5:
                prompts_list.append(cleaned)

        key = "image_prompt" if prompt_type == "image" else "video_prompt"
        for k in range(batch_size):
            if k < len(prompts_list):
                all_plans.append({key: prompts_list[k]})
            else:
                fallback = f"Cinematic shot {k + 1}, {clips[k].get('section_label', 'scene')}"
                all_plans.append({key: fallback})
    else:
        video_prompts: list = []
        image_prompts: list = []
        for line in raw.split("\n"):
            line = line.strip()
            if not line:
                continue
            v_match = re.match(r"^\d+\s*V[\.\)]\s*(.*)", line, re.IGNORECASE)
            i_match = re.match(r"^\d+\s*I[\.\)]\s*(.*)", line, re.IGNORECASE)
            if v_match and v_match.group(1).strip():
                video_prompts.append(v_match.group(1).strip())
            elif i_match and i_match.group(1).strip():
                image_prompts.append(i_match.group(1).strip())
            else:
                cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
                if cleaned and len(cleaned) > 10:
                    video_prompts.append(cleaned)

        for k in range(batch_size):
            vp = video_prompts[k] if k < len(video_prompts) else f"Cinematic shot {k + 1}"
            ip = image_prompts[k] if k < len(image_prompts) else f"Scene {k + 1} establishing frame"
            all_plans.append({"video_prompt": vp, "image_prompt": ip})

    return all_plans[:len(clips)]


# ---------------------------------------------------------------------------
# Short Film Path C — plan scenes from a story description (no audio)
# ---------------------------------------------------------------------------


def plan_short_film_from_story(
    story_description: str,
    characters: Optional[list] = None,
    reference_image_path: Optional[str] = None,
    target_duration: int = 30,
    target_scenes: Optional[int] = None,
    narrative_mode: bool = True,
    fps: int = 24,
    frames_steps: int = 4,
    frames_minimum: int = 5,
    max_new_tokens: int = 1024,
) -> dict:
    """Plan a short film scene structure from a story description.

    Unlike ``plan_dialogue_scenes`` which analyses uploaded audio, this uses
    the LLM to create scenes from scratch — deciding how many scenes there
    are, what dialogue occurs, and how to pace them within *target_duration*.

    Returns ``{"clips": [...], "clip_plans": [...]}``:
    - clips: same format as ``plan_dialogue_scenes`` output
    - clip_plans: same format as ``plan_short_film_prompts`` output
    """
    import json as _json
    import re

    from services.audio_analysis import _snap_to_valid_frames

    if not target_scenes:
        # ~15 seconds per scene, cap at 30 scenes
        target_scenes = max(2, min(30, target_duration // 15))

    has_image = reference_image_path and os.path.isfile(reference_image_path)

    # ── Character context ─────────────────────────────────────────
    char_context = ""
    if characters:
        char_lines = []
        for c in characters:
            name = c.get("name", "")
            desc = c.get("description", "")
            if name:
                char_lines.append(f"  - {name}" + (f": {desc}" if desc else ""))
        if char_lines:
            char_context = "Characters:\n" + "\n".join(char_lines) + "\n\n"

    photo_line = (
        "You are given a REFERENCE IMAGE showing the characters. "
        "Use it to identify the people, their appearance, clothing, and setting.\n"
    ) if has_image else ""
    from services.image_prompt_style import IMAGE_STYLE_GUIDANCE

    photo_line += IMAGE_STYLE_GUIDANCE + "\n"

    char_rule = (
        "- NEVER use character names in image_prompt OR video_prompt — neither the "
        "image editor nor the video model can identify people by name. Instead, "
        "describe each person by their VISIBLE appearance: clothing, hair, position "
        "in frame, based on what you visually see in the attached reference image. "
        "For example, write 'the woman in the white lab coat' instead of a character name.\n"
        "- Character names ARE only allowed in spoken dialogue within the video_prompt.\n"
        "- Describe characters using what you SEE in the image + the character descriptions."
    ) if has_image else (
        "- NEVER use character names in image_prompt OR video_prompt. Instead, describe "
        "each person by their visual appearance: clothing, hair color, position.\n"
        "- Character names ARE only allowed in spoken dialogue within the video_prompt.\n"
        "- Describe characters using only the character descriptions provided."
    )

    # ── Load prompting guides ────────────────────────────────────
    guides_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_guides")

    def _load_guide(filename):
        p = os.path.join(guides_dir, filename)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                content = f.read().strip()
            print(f"[LLM] Loaded guide: {filename} ({len(content)} chars)")
            return content
        return ""

    video_guide = _load_guide("LTX-2_PROMPTING_GUIDE_Embedded_Audio.MD")
    story_guide = _load_guide("Expert short-form storyteller.md") if narrative_mode else ""

    # ── System prompt: scene planner + prompt writer ──────────────
    image_instruction = (
        "- image_prompt: EDITS the reference image to create the OPENING INSTANT before later video transitions. "
        "Show the INITIAL STATE: if clothing will be removed, it's still on; if someone enters, "
        "show the room without them. Focus on WHAT TO CHANGE from reference. "
        "Describe the opening-frame pose and scene state. "
        "Keep later transitions in the video prompt. "
        "Later transitions belong in video_prompt; image_prompt may show action already underway. "
        "NEVER use character names or meta-instructions.\n"
    ) if has_image else (
        "- image_prompt: the OPENING INSTANT before later video transitions — a single still frame in the requested medium. "
        "Show the INITIAL STATE: if clothing will be removed, it's still on; if someone enters, "
        "the room is empty. Describe the opening-frame pose and scene state. "
        "Keep later transitions in the video prompt. "
        "Characters (by appearance, NOT by name), positions, setting, lighting, mood.\n"
    )

    # Build guide sections
    guide_sections = ""
    if video_guide:
        guide_sections += (
            "\n\nVIDEO PROMPTING GUIDE — follow this when writing video_prompt values:\n"
            "---\n"
            f"{video_guide}\n"
            "---\n"
        )
    # NOTE: The Qwen image edit guide is NOT included — its examples conflict
    # with Director mode requirements (uses character names, meta-instructions).
    # The system prompt rules are sufficient for Director image prompts.

    # Narrative vs non-narrative role
    if narrative_mode and story_guide:
        role_section = (
            "You are a short film director, screenwriter, and expert storyteller.\n"
            f"{photo_line}\n{char_context}"
            "Follow this storytelling guide when structuring your scenes:\n"
            "---\n"
            f"{story_guide}\n"
            "---\n\n"
            "The user gives you a STORY CONCEPT. Plan the short film with a clear "
            "narrative arc: setup, rising conflict, climax, and resolution.\n"
        )
    else:
        role_section = (
            f"You are a short film director and screenwriter.\n{photo_line}\n"
            f"{char_context}"
            "The user gives you a CONCEPT. Plan the short film as a sequence of "
            "visually compelling scenes that cover the concept thoroughly. "
            "Focus on variety, pacing, and visual impact rather than narrative arc.\n"
        )

    system_prompt = (
        f"{role_section}"
        f"Break the concept into scenes within {target_duration} seconds total. "
        f"YOU decide how many scenes based on the story — let pacing dictate the cuts.\n"
        "For each scene, write a video_prompt and image_prompt.\n\n"
        "PROMPT TYPES:\n"
        "- video_prompt: a SINGLE CONTINUOUS SHOT — one flowing paragraph following the "
        "video prompting guide below. Each clip can be up to 20 seconds long. "
        "NEVER say 'montage', 'quick cuts', 'cut to'. "
        "Each video_prompt is rendered independently with no memory of other scenes "
        "and the video model does NOT know who any character is. "
        "NEVER use character names in video_prompt — describe people by clothing and "
        "appearance. Character names ARE only allowed in spoken dialogue. "
        "Re-describe every character's clothing, hair, and appearance in EVERY "
        "video_prompt, plus re-state all relevant visual context (weather, time of day, "
        "environment state) within each prompt.\n"
        "CAMERA STYLE — match to the content:\n"
        "- If the concept is someone talking to camera, giving a speech, or having a "
        "simple conversation in one place: use steady, consistent framing (medium or "
        "close-up shots). Minimal camera movement. Keep image_prompts similar across "
        "scenes — same angle, same setting, subtle lighting or expression changes only.\n"
        "- If the concept is a narrative with action, multiple locations, or dramatic "
        "reveals: use varied cinematic shots (over-shoulder, tracking, wide establishing, "
        "close-ups). Vary image_prompts to show different angles, settings, and compositions.\n"
        "- Let the story concept guide you — don't force cinematic complexity onto simple content.\n\n"
        f"{image_instruction}\n"
        "IMAGE PROMPT GUIDE (how to write image_prompt values):\n"
        "The image_prompt EDITS the reference image to create a starting frame for each "
        "scene. Match your approach to the camera style above — vary angle and framing "
        "when the story calls for it, maintain continuity when it doesn't.\n\n"
        "The image editor starts with the reference image and applies your changes. "
        "Focus your prompt on WHAT TO CHANGE — new camera angles, different framing, "
        "new settings, repositioned characters, lighting shifts. You do NOT need to "
        "re-describe things that stay the same as the reference image.\n\n"
        "IMPORTANT — what each prompt does:\n"
        "- image_prompt = the OPENING INSTANT before later video transitions. Describe the shot setup: camera "
        "angle, framing, setting, lighting, character positions.\n"
        "- video_prompt = all motion, action, dialogue, gestures, camera movement\n\n"
        "WHEN TO DESCRIBE CHARACTERS: When you change the setting to a new location, "
        "re-describe characters by clothing/appearance so the editor knows who to place. "
        "When the setting stays the same, you only need to describe characters whose "
        "position changes.\n\n"
        "GOOD image_prompt examples (assuming reference = people sitting on couch in living room):\n"
        "- 'change to a dramatic close-up of the blonde woman in the pink shirt, soft "
        "backlight from the window, shallow depth of field'\n"
        "- 'change the setting to a restaurant at night. The blonde woman in the pink "
        "shirt and the man in the dark shirt sit across from each other at a candlelit table.'\n"
        "- 'change to an over-the-shoulder shot from behind the man in the dark shirt, "
        "looking at the girl in the light blue dress across the room'\n\n"
        "BAD image_prompt examples (NEVER write like this):\n"
        "- 'change to a bright modern living room. Blonde woman in pink shirt sits on "
        "beige couch. Man in dark shirt sits in middle. Girl in light blue dress sits "
        "on right.' — re-describes everything already in the reference with no visual change\n"
        "- 'The girl in blue raises her hand' — this is ACTION, belongs in video_prompt\n"
        "- 'Dr Ava stands in the hallway' — uses character name\n\n"
        "RULES for image_prompt:\n"
        "- Use a mix of shot types (close-ups, wide shots, over-shoulder, etc.) where "
        "appropriate — but continuity between consecutive scenes is fine when it fits.\n"
        "- Focus on WHAT TO CHANGE from the reference. Do not re-describe things that "
        "stay the same.\n"
        "- When setting changes to a new location, describe the new setting AND "
        "re-describe which characters are present by clothing/appearance.\n"
        "- If the user's concept pins the story to a specific location, every scene "
        "stays in that location — do NOT relocate scenes or invent new places for "
        "visual variety.\n"
        "- When setting stays the same, you can keep the same framing or adjust it — "
        "only mention characters whose positions change.\n"
        "- NEVER use character names — describe people by clothing/appearance only, "
        "based on what you visually see in the attached reference image\n"
        "- Character names ARE only allowed in spoken dialogue in the video_prompt\n"
        "- Do NOT start with 'Edit the provided image'\n"
        "- Do NOT use meta-language ('preserve', 'maintain', 'keep unchanged')\n"
        "- image_prompt shows one opening frame in the requested medium. "
        "Preserve the opening pose, including action already underway when requested. "
        "Keep later transitions and subsequent actions in video_prompt.\n"
        "- Carry forward cumulative visual state changes: if a character got wet, "
        "injured, or changed clothes earlier, mention that difference.\n"
        f"{char_rule}\n"
        f"{guide_sections}\n"
        "OUTPUT FORMAT — respond with ONLY a JSON array, no markdown fences, no thinking tags:\n"
        "[\n"
        '  {"title": "Scene title", "duration": 15, '
        '"dialogue": ["Character: \\"Full sentence of dialogue matching clip length\\""], '
        '"scene_type": "dialogue|action|opening|closing", '
        '"video_prompt": "Single flowing paragraph describing action, setting, and lighting. '
        'Character speaks with emotion, \\"Full dialogue woven into the scene with speaker cues '
        'and enough words to fill most of the clip duration.\\" '
        'Camera movement and reaction described.", '
        '"image_prompt": "Starting frame description"}\n'
        "]\n\n"
        "CRITICAL RULES:\n"
        f"- The durations must sum to approximately {target_duration} seconds.\n"
        "- Each scene should be 10-20 seconds long.\n"
        "- Every scene MUST be unique — never repeat the same video_prompt or image_prompt.\n"
        "- Do NOT repeat scenes to fill the duration. Use fewer, longer scenes instead.\n"
        '- DIALOGUE IN VIDEO_PROMPT: Any spoken dialogue MUST appear inside the video_prompt '
        'as quoted text with a speaker cue, woven into the scene description. '
        "The dialogue field is just a metadata summary — the video_prompt is what the "
        "video model actually reads and generates from.\n"
        f"- DIALOGUE LENGTH: Aim for {DIALOGUE_DEFAULT_WORDS_PER_SECOND:g} words per second "
        f"during speech, allowing up to {DIALOGUE_MAX_WORDS_PER_SECOND:g}. A 10s speech "
        "interval targets 28 words (maximum 30). Leave time for action and reactions; "
        "do not add dialogue just to fill the budget."
    )

    user_prompt = f"Story Concept: {story_description}"

    batch_images = [reference_image_path] if has_image else None

    print(f"[LLM] Planning short film from story: {target_scenes} scenes, {target_duration}s")
    print(f"[LLM] Story: {story_description}")
    print(f"[LLM] Token budget: {target_scenes * 400 + 256} content + 8192 thinking = {target_scenes * 400 + 256 + 8192} total")

    # Scale tokens to scene count — each scene needs ~200 tokens of JSON
    # Guide-quality prompts are longer (~400 tokens/scene with rich descriptions)
    tokens_needed = max(max_new_tokens, target_scenes * 400 + 256)

    # Reserve extra tokens for model thinking/reasoning so it doesn't eat
    # into the content budget. The 27B model can use 5000+ thinking tokens.
    thinking_budget = 8192

    raw = generate_streaming(
        prompt=user_prompt,
        system_prompt=system_prompt,
        max_new_tokens=tokens_needed,
        temperature=0.8,
        image_paths=batch_images,
        thinking_budget=thinking_budget,
    )

    print(f"[LLM] Story plan output:\n{raw}")

    # ── Parse JSON response ───────────────────────────────────────
    cleaned = raw.strip()

    # Strip thinking blocks (Qwen <think>...</think> and Gemma <|channel>thought\n...<channel|>)
    cleaned = _strip_thinking_tags(cleaned).strip()

    # Strip markdown fences if present
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    scenes = []
    try:
        scenes = _json.loads(cleaned)
    except _json.JSONDecodeError:
        # Try to find the LAST JSON array (skip any in think block remnants)
        matches = list(re.finditer(r"\[[\s\S]*?\](?=\s*$)", cleaned))
        if matches:
            try:
                scenes = _json.loads(matches[-1].group())
            except _json.JSONDecodeError:
                pass
        if not scenes:
            # Broader search
            match = re.search(r"\[[\s\S]*\]", cleaned)
            if match:
                try:
                    scenes = _json.loads(match.group())
                except _json.JSONDecodeError:
                    pass

    # If full parse failed, try to salvage complete JSON objects from truncated output
    if not scenes:
        obj_pattern = re.finditer(
            r'\{\s*"title"\s*:.*?"image_prompt"\s*:\s*"[^"]*"\s*\}',
            cleaned, re.DOTALL,
        )
        salvaged = [m.group() for m in obj_pattern]
        for s in salvaged:
            try:
                scenes.append(_json.loads(s))
            except _json.JSONDecodeError:
                continue
        if scenes:
            print(f"[LLM] Salvaged {len(scenes)} complete scenes from truncated output")

    if not scenes:
        # Fallback: create evenly spaced scenes
        print("[LLM] WARNING: Could not parse scene plan, using fallback")
        scene_dur = target_duration / target_scenes
        for i in range(target_scenes):
            scenes.append({
                "title": f"Scene {i + 1}",
                "duration": scene_dur,
                "dialogue": [],
                "scene_type": "action",
                "video_prompt": f"Cinematic shot {i + 1}, characters in motion",
                "image_prompt": f"Scene {i + 1} establishing frame",
            })

    # ── Post-process: deduplicate and cap dialogue ────────────────
    # Remove scenes with identical video_prompt (LLM repetition loop)
    seen_prompts = set()
    unique_scenes = []
    for scene in scenes:
        vp = scene.get("video_prompt", "")
        if vp not in seen_prompts:
            seen_prompts.add(vp)
            unique_scenes.append(scene)
        else:
            print(f"[LLM] Removed duplicate scene: {scene.get('title', '?')}")
    if len(unique_scenes) < len(scenes):
        print(f"[LLM] Deduplicated {len(scenes)} → {len(unique_scenes)} scenes")
        scenes = unique_scenes

    # Cap dialogue lines per scene to prevent repetition loops
    MAX_DIALOGUE_LINES = 6
    for scene in scenes:
        dialogue = scene.get("dialogue", [])
        if len(dialogue) > MAX_DIALOGUE_LINES:
            print(f"[LLM] Capped dialogue in '{scene.get('title', '?')}': {len(dialogue)} → {MAX_DIALOGUE_LINES} lines")
            scene["dialogue"] = dialogue[:MAX_DIALOGUE_LINES]

    # ── Dialogue budget check: ask LLM to rewrite over-budget scenes ──
    # Apply the shared admission ceiling, not the lower default writing pace.
    over_budget = []
    for i, scene in enumerate(scenes):
        vp = scene.get("video_prompt", "")
        duration = float(scene.get("duration", 15))
        max_words = int(duration * DIALOGUE_MAX_WORDS_PER_SECOND)
        quotes = re.findall(r'"([^"]*)"', vp)
        if not quotes:
            continue
        total_words = sum(len(q.split()) for q in quotes)
        if total_words > max_words:
            over_budget.append((i, scene, total_words, max_words))

    if over_budget:
        print(f"[LLM] {len(over_budget)} scene(s) have dialogue over budget, requesting rewrite")
        rewrite_lines = []
        for idx, scene, actual, budget in over_budget:
            rewrite_lines.append(
                f"Scene {idx + 1} \"{scene.get('title', '')}\" ({scene.get('duration', 15)}s): "
                f"has {actual} words of dialogue, max {budget}. "
                f"Current video_prompt: {scene.get('video_prompt', '')}"
            )

        rewrite_prompt = (
            "The following scenes have too much spoken dialogue for their duration. "
            f"Aim for {DIALOGUE_DEFAULT_WORDS_PER_SECOND:g} words per second during speech, "
            f"with a maximum of {DIALOGUE_MAX_WORDS_PER_SECOND:g}. Leave room for requested "
            "action and pauses.\n\n"
            "Condense the dialogue in each video_prompt to fit the word budget. "
            "Keep the same meaning and narrative flow — just say it more concisely. "
            "Keep all non-dialogue parts (action, camera, setting) unchanged.\n\n"
            + "\n\n".join(rewrite_lines) + "\n\n"
            "Output ONLY the rewritten video_prompt for each scene, numbered to match:\n"
            f"Format: '{over_budget[0][0] + 1}. rewritten video_prompt'"
        )

        rewrite_raw = generate(
            prompt=rewrite_prompt,
            system_prompt="You condense dialogue to fit time constraints while preserving meaning and story continuity.",
            max_new_tokens=len(over_budget) * 200,
            temperature=0.5,
            thinking_budget=1024,
        )
        print(f"[LLM] Rewrite output:\n{rewrite_raw}")

        # Parse rewritten prompts and apply them
        for line in rewrite_raw.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^(\d+)[\.\)]\s*(.*)", line)
            if m:
                scene_num = int(m.group(1))
                new_vp = m.group(2).strip()
                if len(new_vp) < 20:
                    continue
                # Find the matching over-budget scene
                for idx, scene, actual, budget in over_budget:
                    if idx + 1 == scene_num:
                        # Verify the rewrite actually reduced dialogue
                        new_quotes = re.findall(r'"([^"]*)"', new_vp)
                        new_word_count = sum(len(q.split()) for q in new_quotes)
                        print(f"[LLM] Scene {scene_num} dialogue: {actual} → {new_word_count} words (budget: {budget})")
                        scene["video_prompt"] = new_vp
                        # Update dialogue metadata from the new prompt
                        if new_quotes:
                            scene["dialogue"] = [f'"{q}"' for q in new_quotes]
                        break

    # ── Convert scenes to clip dicts ──────────────────────────────
    clips = []
    clip_plans = []
    current_time = 0.0

    for i, scene in enumerate(scenes):
        scene_dur = float(scene.get("duration", target_duration / len(scenes)))
        scene_dur = max(3.0, min(scene_dur, 20.0))  # clamp to reasonable range

        clip_start = round(current_time, 3)
        clip_end = round(current_time + scene_dur, 3)

        dialogue = scene.get("dialogue", [])
        scene_type = scene.get("scene_type", "dialogue" if dialogue else "action")

        clips.append({
            "start": clip_start,
            "end": clip_end,
            "beat_count": 0,
            "section_label": scene_type,
            "energy": 0.5,
            "suggested_prompt_hint": scene.get("title", f"Scene {i + 1}"),
            "duration_frames": _snap_to_valid_frames(scene_dur, fps, frames_steps, frames_minimum),
            "dominant_speaker": None,
            "dialogue_lines": dialogue,
        })

        clip_plans.append({
            "video_prompt": scene.get("video_prompt", f"Cinematic shot {i + 1}"),
            "image_prompt": scene.get("image_prompt", f"Scene {i + 1} establishing frame"),
        })

        current_time += scene_dur

    return {"clips": clips, "clip_plans": clip_plans}
