"""Server-side Director pipeline.

Orchestrates the full Director flow (LLM planning → image gen → video gen)
in a background thread so it can run without the browser being open.

Supports two planning backends:
  - Legacy: direct calls to llm_service (old monolithic approach)
  - New:    DirectorOrchestrator with layered architecture (planners → renderers → validators)

Controlled by feature flags in params or server config.
"""

import os
import copy
import hashlib
import re
import time
import json
import uuid
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from functools import wraps
from fractions import Fraction
from typing import Optional

from services.job_lifecycle import (
    GENERATED_MEDIA_EXTENSIONS,
    request_cancel,
    snapshot_job,
)
from services.director_model_compat import (
    DIRECTOR_PIPELINE_TYPES,
    assess_director_model,
)
from services.director_video_strategy import (
    BOUNDED_START_END,
    OMNI_REFERENCE,
    ROLLING_WINDOW,
    SHOT_IMAGE_GENERATE,
    SHOT_IMAGE_PROMPT_ONLY,
    SHOT_IMAGE_POLICIES,
    SHOT_IMAGES_DIRECT_REFERENCES,
    adapt_bounded_timeline,
    apply_independent_shot_context,
    build_director_video_execution_profile,
    resolve_shot_image_policy,
    shot_images_required,
    supports_director_seamless,
    validate_director_execution_frames,
    video_strategy,
)
from services.h3_window_planner import compute_h3_window_boundaries
from services.director.source_contract import director_audio_policy
from services.text_integrity import repair_payload
from services.director_music_timing import music_output_frame_total
from services.video_encoding import get_video_encoding
from models.minimax_h3.reference_manifest import (
    split_exact_drive_audio_reference,
    validate_reference_manifest,
)

# These will be set by launch.py on startup
_jobs: dict = None          # reference to launch._jobs
_run_generation = None      # reference to launch._run_generation
_wgp = None                 # reference to wgp module
_gen_lock = None            # reference to launch._gen_lock
_active_gen_states = None   # reference to launch._active_gen_states (abort signaling)
_terminal_callback = None   # top-level Director completion notification
_queue_terminal_callback = None  # complete Director queue notification
_prepare_generation_engine = None  # optional per-child engine snapshot callback

_pipelines: dict = {}
_pipeline_lock = threading.Lock()
_pipeline_file_lock = threading.RLock()
_pipeline_threads: dict[str, threading.Thread] = {}
_pipeline_child_jobs: dict[str, set[str]] = {}
_pipeline_starting: set[str] = set()
_pipeline_operations: set[str] = set()
_pipeline_deleting: set[str] = set()
_pipeline_repairs: dict[str, dict] = {}
_REPAIR_ACTIVE_STATUSES = {"queued", "running", "cancelling"}
_GENERATION_SETTLE_GRACE_S = 10.0
_DIRECTOR_TITLE_CARD_FIELDS = frozenset({
    "text", "subtitle", "role", "style", "background_color", "text_color",
    "duration_seconds",
})
_DIRECTOR_TITLE_CARD_MAX = 12
_DIRECTOR_TITLE_CARD_AUDIO_LOCK_MESSAGE = (
    "Intertitles cannot be inserted into music, source-audio, or Seamless "
    "timelines because they change the analyzed audio-to-picture timing. "
    "Use the Editor's reserved-timeline workflow to place an intertitle "
    "without shifting the soundtrack."
)

# Director's render queue is deliberately separate from the low-level WanGP
# generation queue.  One entry represents a complete, immutable Director
# project revision (planning + images + video), while the WanGP queue contains
# the child renders created by that revision.  Keeping the two layers separate
# lets a user prepare several projects, close the browser, and start or pause
# the all-night queue without mutating a run that is already in flight.
_director_queue_lock = threading.RLock()
_director_queue_state: Optional[dict] = None
_director_queue_base: Optional[str] = None
_director_queue_worker: Optional[threading.Thread] = None
_DIRECTOR_QUEUE_FILENAME = "_director_queue.json"
_DIRECTOR_QUEUE_VERSION = 1
_DIRECTOR_QUEUE_TERMINAL = {"completed", "failed", "cancelled"}
_LTX25_MUSIC_VIDEO_SYNC_CONTRACT = (
    "SOURCE-AUDIO LIP SYNC: Keep the supplied track as the source of sound. "
    "Synchronize lip movement only for a person this shot explicitly assigns "
    "to an audible vocal part, and only while that part is present; keep their "
    "lips relaxed and closed through instrumental gaps. Preserve every other "
    "subject's assigned action. The soundtrack alone does not require anyone "
    "to appear on screen."
)
_DIRECTOR_VOCAL_PERFORMANCE_RE = re.compile(
    r"\b(?:lip[-\s]?sync(?:s|ing|ed)?|sing(?:s|ing|er|ers)?|"
    r"rap(?:s|ping|per|pers)?|vocalist(?:s)?|lyrics?|chorus|verse)\b",
    re.IGNORECASE,
)
_CANCELLED_ARTIFACT_FIELDS = {
    "output_files",
    "clip_images",
    "_clip_keyframes",
    "_clip_video_files",
    "_clip_timings",
}


class PipelineBusyError(RuntimeError):
    """Raised when a Dashboard mutation conflicts with active pipeline work."""


class DirectorModelCompatibilityError(ValueError):
    """Raised before Director submits work to an incompatible model."""


def _director_hardware_snapshot() -> dict:
    """Read the same cached hardware facts used by Studio's H3 preflight."""

    # The server runs as __main__ under Pinokio. Importing launch again here
    # would execute its startup a second time just to preview a clip limit.
    for name in ("launch", "__main__"):
        getter = getattr(sys.modules.get(name), "_get_cached_hardware", None)
        if callable(getter):
            try:
                return dict(getter() or {})
            except Exception:
                pass
    try:
        from services.hardware_detect import detect_hardware

        return dict(detect_hardware() or {})
    except Exception:
        return {"gpu_vram_gb": 0.0}


def _director_uses_fixed_media_strength(
    video_model: str,
    model_def: Optional[dict] = None,
) -> bool:
    """Return whether Director must keep image/audio conditioning at 1.0."""

    identifiers = (
        str(video_model or "").lower(),
        str((model_def or {}).get("architecture") or "").lower(),
    )
    return any(
        value.startswith(("minimax_h3", "ltx2_25"))
        for value in identifiers
    )


def _apply_ltx25_music_video_sync_contract(
    prompts: list[str],
    *,
    video_model: str,
    model_def: Optional[dict],
    pipeline_type: str,
    audio_path: Optional[str],
) -> list[str]:
    """Give LTX-2.5 the explicit trigger it needs for source-audio lip sync.

    The soundtrack slice is already sample-accurate. LTX-2.5 nevertheless
    tends to treat a generic ``sings`` or ``raps`` prompt as unconstrained
    performance unless the visual prompt explicitly says ``lip-syncs``.
    Append the contract after all creative prompt-polish passes so it cannot
    be omitted or paraphrased away. The wording is conditional, so an
    instrumental/atmospheric shot does not invent a vocalist.
    """

    identifiers = (
        str(video_model or "").lower(),
        str((model_def or {}).get("architecture") or "").lower(),
    )
    if (
        pipeline_type != "music_video"
        or not audio_path
        or not any(value.startswith("ltx2_25") for value in identifiers)
    ):
        return list(prompts)

    contracted: list[str] = []
    for prompt in prompts:
        text = str(prompt or "").strip()
        if _LTX25_MUSIC_VIDEO_SYNC_CONTRACT not in text:
            # Keep this on the same logical prompt line. Multi-clip dispatch
            # historically treated any newline as a sliding-window boundary,
            # which meant the sync contract became an unused second window
            # instead of conditioning the clip that was actually rendered.
            text = f"{text.rstrip()} {_LTX25_MUSIC_VIDEO_SYNC_CONTRACT}".strip()
        contracted.append(text)
    return contracted


def _is_ltx25_model(video_model: str, model_def: Optional[dict]) -> bool:
    """Return whether a selected Director model uses LTX-2.5."""

    identifiers = (
        str(video_model or "").lower(),
        str((model_def or {}).get("architecture") or "").lower(),
    )
    return any(value.startswith("ltx2_25") for value in identifiers)


def _director_requests_vocal_performance(params: dict) -> bool:
    """Return whether the supplied song/project contains visible vocals."""

    lyrics = params.get("lyrics")
    if isinstance(lyrics, (list, tuple)):
        for entry in lyrics:
            if isinstance(entry, dict):
                value = entry.get("text") or entry.get("lyrics") or ""
            else:
                value = entry
            if str(value or "").strip():
                return True
    elif str(lyrics or "").strip():
        return True
    return bool(
        _DIRECTOR_VOCAL_PERFORMANCE_RE.search(
            str(params.get("scene_description") or "")
        )
    )


def normalize_director_title_cards(
    values,
    *,
    clip_count: Optional[int] = None,
    advisory: bool = False,
    pipeline_type: Optional[str] = None,
    has_source_audio: Optional[bool] = None,
    seamless: Optional[bool] = None,
) -> list[dict]:
    """Normalize detached Director cards while preserving their exact copy.

    ``after_clip`` is a one-based anchor into the authored clip sequence and
    is deliberately kept outside the renderer's visual-card schema. Planner
    suggestions are advisory: malformed rows are logged and skipped. Explicit
    authored input raises ``ValueError`` so request handlers can return 422.
    """

    from services.title_cards import normalize_title_card

    if values is None:
        return []
    if not isinstance(values, list):
        message = "title_cards must be a list."
        if advisory:
            print(f"[Director] Ignoring malformed title-card suggestions: {message}")
            return []
        raise ValueError(message)

    candidates = values
    if len(candidates) > _DIRECTOR_TITLE_CARD_MAX:
        message = (
            "title_cards may contain at most "
            f"{_DIRECTOR_TITLE_CARD_MAX} cards."
        )
        if not advisory:
            raise ValueError(message)
        print(f"[Director] {message} Excess planner suggestions were ignored.")
        candidates = candidates[:_DIRECTOR_TITLE_CARD_MAX]

    normalized_cards: list[dict] = []
    for index, raw in enumerate(candidates):
        try:
            if not isinstance(raw, dict):
                raise ValueError("each title card must be an object.")
            allowed = _DIRECTOR_TITLE_CARD_FIELDS | {"after_clip"}
            unknown = set(raw) - allowed
            if unknown:
                name = sorted(str(value) for value in unknown)[0]
                raise ValueError(f"unsupported title-card field: {name}.")

            card = normalize_title_card({
                key: raw[key]
                for key in _DIRECTOR_TITLE_CARD_FIELDS
                if key in raw
            })
            if card["role"] == "intertitle":
                anchor = raw.get("after_clip")
                if (
                    isinstance(anchor, bool)
                    or not isinstance(anchor, int)
                    or anchor < 1
                ):
                    raise ValueError(
                        "intertitles require a positive one-based after_clip anchor."
                    )
                if clip_count is not None and anchor > int(clip_count):
                    raise ValueError(
                        f"after_clip must be between 1 and {int(clip_count)}."
                    )
                card["after_clip"] = anchor
            elif "after_clip" in raw:
                raise ValueError(
                    "opening and end cards cannot have an after_clip anchor."
                )
            normalized_cards.append(card)
        except (TypeError, ValueError) as error:
            if not advisory:
                raise ValueError(f"Title card {index + 1}: {error}") from error
            print(
                f"[Director] Ignoring malformed title-card suggestion "
                f"{index + 1}: {error}"
            )
    policy_supplied = (
        pipeline_type is not None
        or has_source_audio is not None
        or seamless is not None
    )
    if policy_supplied and any(
        card["role"] == "intertitle" for card in normalized_cards
    ):
        audio_locked = (
            str(pipeline_type or "") == "music_video"
            or bool(has_source_audio)
            or bool(seamless)
        )
        if audio_locked:
            if not advisory:
                raise ValueError(_DIRECTOR_TITLE_CARD_AUDIO_LOCK_MESSAGE)
            print(
                "[Director] Ignoring planner-suggested intertitles in this "
                f"audio-locked or Seamless project. {_DIRECTOR_TITLE_CARD_AUDIO_LOCK_MESSAGE}"
            )
            normalized_cards = [
                card for card in normalized_cards if card["role"] != "intertitle"
            ]
    return normalized_cards


def _director_title_cards_for_pipeline(params: dict, clip_count: int) -> list[dict]:
    advisory = params.get("_director_title_cards_advisory") is True
    return normalize_director_title_cards(
        params.get("title_cards"),
        clip_count=clip_count,
        advisory=advisory,
        pipeline_type=str(params.get("pipeline_type") or "music_video"),
        has_source_audio=bool(params.get("audio_path")),
        seamless=bool(params.get("seamless", True)),
    )


def _resolve_director_title_card_anchors(
    cards: list[dict],
    *,
    source_clip_count: int,
    clip_plans: list[dict],
    planned_clips: list[dict],
    advisory: bool = False,
) -> list[dict]:
    """Translate authored shot anchors to the final native clip boundaries."""

    resolved = []
    final_count = len(clip_plans)
    for index, raw in enumerate(cards):
        card = copy.deepcopy(raw)
        if card.get("role") != "intertitle":
            resolved.append(card)
            continue

        source_index = int(card["after_clip"]) - 1
        matches: list[tuple[int, list[int]]] = []
        for final_index in range(final_count):
            plan = clip_plans[final_index] if final_index < len(clip_plans) else {}
            planned = planned_clips[final_index] if final_index < len(planned_clips) else {}
            source_indices = (
                plan.get("_director_source_clip_indices")
                or planned.get("_director_source_clip_indices")
            )
            if isinstance(source_indices, list):
                normalized_indices = []
                for value in source_indices:
                    if isinstance(value, bool):
                        continue
                    try:
                        normalized_indices.append(int(value))
                    except (TypeError, ValueError, OverflowError):
                        continue
            elif final_count == source_clip_count:
                normalized_indices = [final_index]
            else:
                normalized_indices = []
            if source_index in normalized_indices:
                matches.append((final_index, normalized_indices))

        try:
            if not matches:
                raise ValueError(
                    "the intertitle anchor no longer matches a rendered clip boundary."
                )
            final_index, source_indices = matches[-1]
            if any(value > source_index for value in source_indices):
                raise ValueError(
                    "the requested intertitle boundary was merged into a later clip."
                )
            card["after_clip"] = final_index + 1
            resolved.append(card)
        except ValueError as error:
            if not advisory:
                raise ValueError(f"Title card {index + 1}: {error}") from error
            print(
                f"[Director] Ignoring planner-suggested intertitle "
                f"{index + 1}: {error}"
            )
    return resolved


def _director_title_card_schema() -> dict:
    """Optional JSON field accepted alongside a plan's shot rows."""

    return {
        "type": "array",
        "maxItems": _DIRECTOR_TITLE_CARD_MAX,
        "items": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "maxLength": 500},
                "subtitle": {"type": "string", "maxLength": 1000},
                "role": {"type": "string", "enum": ["opening", "intertitle", "end"]},
                "style": {"type": "string", "enum": ["minimal", "classic", "bold"]},
                "background_color": {"type": "string"},
                "text_color": {"type": "string"},
                "duration_seconds": {"type": "number", "minimum": 0.5, "maximum": 15},
                "after_clip": {"type": "integer", "minimum": 1},
            },
            "required": ["text", "role"],
            "additionalProperties": False,
        },
    }


def _extend_director_title_card_schema(schema):
    """Allow optional detached cards without changing existing shot grammar."""

    if not isinstance(schema, dict):
        return schema
    result = copy.deepcopy(schema)
    card_schema = _director_title_card_schema()
    if result.get("type") == "array":
        items = result.get("items")
        properties = items.get("properties") if isinstance(items, dict) else None
        if isinstance(properties, dict) and (
            "video_prompt" in properties or "scene_goal" in properties
        ):
            properties.setdefault("title_cards", card_schema)
        return result

    properties = result.get("properties")
    if isinstance(properties, dict):
        shots = properties.get("shots")
        if isinstance(shots, dict) and shots.get("type") == "array":
            properties.setdefault("title_cards", card_schema)
    return result


def _director_title_card_canvas(params: dict) -> tuple[int, int, float]:
    profile = _director_video_execution_profile(params)
    video_params = params.get("video_params") or {}
    resolution = (
        profile.get("normalized_resolution")
        or video_params.get("resolution")
        or "1280x720"
    )
    try:
        width_text, height_text = str(resolution).lower().split("x", 1)
        width, height = int(width_text), int(height_text)
    except (TypeError, ValueError):
        width, height = 1280, 720
    width = width - (width % 2)
    height = height - (height % 2)
    if width < 64 or height < 64 or width > 4096 or height > 4096:
        width, height = 1280, 720

    fps = profile.get("fps") or params.get("fps")
    if fps is None:
        video_model = params.get("video_model") or ""
        getter = getattr(_wgp, "get_model_def", None)
        if video_model and callable(getter):
            try:
                fps = (getter(video_model) or {}).get("fps")
            except Exception:
                fps = None
    try:
        fps = float(fps or 24)
    except (TypeError, ValueError):
        fps = 24.0
    if not math.isfinite(fps) or fps < 1 or fps > 120:
        fps = 24.0
    return width, height, fps


def _director_media_tools() -> tuple[str, str]:
    ffmpeg = os.environ.get("FFMPEG_BINARY")
    if not ffmpeg:
        try:
            from shared.utils.video_decode import _resolve_media_binary

            ffmpeg = _resolve_media_binary("ffmpeg")
        except Exception:
            ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found; Director cannot join title cards.")
    ffprobe = os.environ.get("FFPROBE_BINARY")
    if not ffprobe:
        sibling = os.path.join(os.path.dirname(ffmpeg), "ffprobe.exe" if os.name == "nt" else "ffprobe")
        ffprobe = sibling if os.path.isfile(sibling) else shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("FFprobe was not found; Director cannot safely preserve clip audio.")
    return str(ffmpeg), str(ffprobe)


def _director_video_has_audio(path: str, *, ffprobe: Optional[str] = None) -> bool:
    if ffprobe is None:
        _ffmpeg, ffprobe = _director_media_tools()
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0", path,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Could not inspect audio streams in title-card join input: {os.path.basename(path)}"
        )
    return bool(result.stdout.strip())


def _director_media_duration(path: str, *, ffprobe: str) -> float:
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", path,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        duration = float(result.stdout.strip())
    except (TypeError, ValueError):
        duration = 0.0
    if result.returncode != 0 or not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(
            f"Could not read the duration of title-card join input: {os.path.basename(path)}"
        )
    return duration


def _director_title_card_video_only(path: str, *, cache_dir: str, ffmpeg: str) -> str:
    token = hashlib.sha256(os.path.realpath(path).encode("utf-8")).hexdigest()[:16]
    target = os.path.join(cache_dir, f"{token}_video_only.mp4")
    if os.path.isfile(target) and os.path.getsize(target) > 0:
        return target
    result = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", path, "-map", "0:v:0", "-c:v", "copy", "-an",
            "-movflags", "+faststart", target,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not os.path.isfile(target) or os.path.getsize(target) <= 0:
        raise RuntimeError(
            "Could not prepare a silent title-card segment: "
            f"{(result.stderr or 'FFmpeg failed').strip()[-300:]}"
        )
    return target


def _director_add_silent_audio(
    path: str,
    *,
    cache_dir: str,
    ffmpeg: str,
    ffprobe: str,
) -> str:
    token = hashlib.sha256(os.path.realpath(path).encode("utf-8")).hexdigest()[:16]
    target = os.path.join(cache_dir, f"{token}_with_silence.mp4")
    if os.path.isfile(target) and os.path.getsize(target) > 0:
        return target
    duration = _director_media_duration(path, ffprobe=ffprobe)
    result = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", path,
            "-f", "lavfi", "-t", f"{duration:.9f}", "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", target,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not os.path.isfile(target) or os.path.getsize(target) <= 0:
        raise RuntimeError(
            "Could not preserve clip audio while inserting a title card: "
            f"{(result.stderr or 'FFmpeg failed').strip()[-300:]}"
        )
    return target


def _director_render_title_cards(
    cards: list[dict],
    *,
    out_dir: str,
    pid: str,
    params: dict,
) -> list[dict]:
    from services.title_cards import render_title_card

    width, height, fps = _director_title_card_canvas(params)
    safe_pid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(pid or "director"))[:80]
    card_dir = os.path.join(out_dir, "_director_title_cards", safe_pid)
    os.makedirs(card_dir, exist_ok=True)
    rendered: list[dict] = []
    for index, card in enumerate(cards):
        render_fields = {
            key: card[key]
            for key in _DIRECTOR_TITLE_CARD_FIELDS
            if key in card
        }
        fingerprint = json.dumps(
            {"card": render_fields, "width": width, "height": height, "fps": fps},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        token = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:20]
        output_path = os.path.join(card_dir, f"card_{token}.mp4")
        if not os.path.isfile(output_path) or os.path.getsize(output_path) <= 0:
            result = render_title_card(
                render_fields,
                output_path,
                width=width,
                height=height,
                fps=fps,
                ffmpeg_path=os.environ.get("FFMPEG_BINARY") or None,
            )
            warnings = result.get("warnings") or []
            for warning in warnings:
                print(f"[Pipeline {pid}] Title card {index + 1}: {warning}")
        rendered.append({**card, "asset_path": output_path})
    return rendered


def _interleave_director_title_cards(
    video_files: list[str],
    cards: list[dict],
    rendered_cards: list[dict],
) -> list[str]:
    by_boundary: dict[int, list[str]] = {}
    for card, rendered in zip(cards, rendered_cards):
        if card.get("role") == "intertitle":
            by_boundary.setdefault(int(card["after_clip"]), []).append(
                rendered["asset_path"]
            )
    ordered: list[str] = []
    for index, video_file in enumerate(video_files, start=1):
        ordered.append(video_file)
        ordered.extend(by_boundary.get(index, []))
    return ordered


def _director_join_title_card_segments(
    video_files: list[str],
    output_path: str,
    *,
    preserve_embedded_audio: bool,
    cache_dir: str,
    abort_callback=None,
) -> None:
    if not video_files:
        raise ValueError("No clips are available for the Director title-card join.")
    ffmpeg, ffprobe = _director_media_tools()
    join_files = []
    for path in video_files:
        if preserve_embedded_audio:
            if _director_video_has_audio(path, ffprobe=ffprobe):
                join_files.append(path)
            else:
                join_files.append(_director_add_silent_audio(
                    path, cache_dir=cache_dir, ffmpeg=ffmpeg, ffprobe=ffprobe,
                ))
        else:
            join_files.append(_director_title_card_video_only(
                path, cache_dir=cache_dir, ffmpeg=ffmpeg,
            ))

    output_config = getattr(_wgp, "server_config", {}) or {}
    encoding = get_video_encoding(
        output_config.get("video_output_codec", "libx264_8"),
        output_config.get("video_container", "mp4"),
    )
    ok = _wgp.concatenate_multi_clip_videos(
        join_files,
        output_path,
        None,
        abort_callback=abort_callback,
        codec_type=encoding["codec_type"],
        container=encoding["container"],
    )
    if not ok or not os.path.isfile(output_path) or os.path.getsize(output_path) <= 0:
        raise RuntimeError("FFmpeg could not join the Director title-card segments.")


def _director_title_card_join_path(
    base_path: str,
    *,
    out_dir: str,
    multiclip: bool = False,
) -> str:
    output_config = getattr(_wgp, "server_config", {}) or {}
    encoding = get_video_encoding(
        output_config.get("video_output_codec", "libx264_8"),
        output_config.get("video_container", "mp4"),
    )
    extension = encoding["extension"]
    stem = os.path.splitext(os.path.basename(base_path))[0]
    marker = re.search(r"_multiclip(?:_|$)", stem, flags=re.IGNORECASE)
    if marker or multiclip:
        if marker:
            stem = stem[:marker.start()]
        output_name = f"{stem}_titlecards_multiclip{extension}"
    else:
        output_name = f"{stem}_titlecards{extension}"
    output_path = os.path.join(out_dir, output_name)
    while os.path.exists(output_path):
        output_name = f"{os.path.splitext(output_name)[0]}_{uuid.uuid4().hex[:8]}{extension}"
        output_path = os.path.join(out_dir, output_name)
    return output_path


def _write_director_title_card_manifest(
    output_path: str,
    *,
    pid: str,
    params: dict,
    cards: list[dict],
    source_files: list[str],
) -> None:
    output_config = getattr(_wgp, "server_config", {}) or {}
    encoding = get_video_encoding(
        output_config.get("video_output_codec", "libx264_8"),
        output_config.get("video_container", "mp4"),
    )
    with _pipeline_file_lock:
        _write_pipeline_json_unlocked(
            os.path.splitext(output_path)[0] + ".meta.json",
            {
                "params": {
                    "_director_pipeline_id": pid,
                    "video_quality": encoding["codec_type"],
                    "video_container": encoding["container"],
                },
                "director_pipeline_id": pid,
                "director_artifact_kind": "joined",
                "generation_mode": "video",
                "created_at": time.time(),
                "output_filename": os.path.basename(output_path),
                "director_source_clips": [os.path.basename(path) for path in source_files],
                "director_title_cards": copy.deepcopy(cards),
                "pipeline_type": params.get("pipeline_type", "music_video"),
            },
        )


def _director_find_master_output(
    output_files: list[str],
    *,
    clip_count: int,
    seamless: bool,
) -> Optional[str]:
    candidates = [
        filename
        for filename in output_files
        if filename and "_multiclip" in os.path.splitext(filename)[0].lower()
    ]
    if candidates:
        return candidates[-1]
    if seamless and output_files:
        return output_files[-1]
    if len(output_files) > clip_count:
        return output_files[-1]
    if clip_count == 1 and output_files:
        return output_files[-1]
    return None


def _apply_director_title_cards_to_outputs(
    pid: str,
    params: dict,
    output_files: list[str],
    clip_plans: list[dict],
    *,
    out_dir: str,
    abort_callback=None,
) -> list[str]:
    cards = params.get("_director_title_cards_resolved") or []
    if not cards:
        return output_files or []
    advisory = params.get("_director_title_cards_advisory") is True
    try:
        cards = normalize_director_title_cards(
            cards, clip_count=len(clip_plans), advisory=advisory,
        )
        if not cards:
            return output_files or []
        rendered = _director_render_title_cards(
            cards, out_dir=out_dir, pid=pid, params=params,
        )
        results = list(output_files or [])
        master_name = _director_find_master_output(
            results,
            clip_count=len(clip_plans),
            seamless=bool(params.get("seamless", True)),
        )
        if not master_name:
            raise RuntimeError(
                "Director completed without a joined master to receive its title cards."
            )
        master_path = master_name if os.path.isabs(master_name) else os.path.join(out_dir, master_name)
        if not os.path.isfile(master_path):
            raise RuntimeError("The Director master video was not found for title-card finishing.")
        is_multiclip = (
            not bool(params.get("seamless", True))
            or len(results) > len(clip_plans)
        )

        source_files = [master_path]
        cache_dir = os.path.dirname(rendered[0]["asset_path"])
        intertitles = [card for card in cards if card["role"] == "intertitle"]
        if intertitles:
            clip_names = _clip_video_slots(output_files, len(clip_plans))
            if len(clip_names) != len(clip_plans) or any(not name for name in clip_names):
                raise RuntimeError(
                    "Director needs every per-clip video before inserting intertitles."
                )
            clip_paths = [
                name if os.path.isabs(name) else os.path.join(out_dir, name)
                for name in clip_names
            ]
            ordered = _interleave_director_title_cards(
                clip_paths, cards, rendered,
            )
            preserve_audio = any(
                _director_video_has_audio(path)
                for path in clip_paths
            )
            intermediate_path = _director_title_card_join_path(
                master_path,
                out_dir=out_dir,
                multiclip=is_multiclip,
            )
            _director_join_title_card_segments(
                ordered,
                intermediate_path,
                preserve_embedded_audio=preserve_audio,
                cache_dir=cache_dir,
                abort_callback=abort_callback,
            )
            source_files = clip_paths
            master_path = intermediate_path

        edge_cards = [
            (card, rendered_card)
            for card, rendered_card in zip(cards, rendered)
            if card["role"] in {"opening", "end"}
        ]
        opening_paths = [item["asset_path"] for card, item in edge_cards if card["role"] == "opening"]
        end_paths = [item["asset_path"] for card, item in edge_cards if card["role"] == "end"]
        if opening_paths or end_paths:
            base_has_audio = _director_video_has_audio(master_path)
            if not base_has_audio:
                opening_paths = [
                    _director_title_card_video_only(path, cache_dir=cache_dir, ffmpeg=_director_media_tools()[0])
                    for path in opening_paths
                ]
                end_paths = [
                    _director_title_card_video_only(path, cache_dir=cache_dir, ffmpeg=_director_media_tools()[0])
                    for path in end_paths
                ]
            wrapped_path = _director_title_card_join_path(
                master_path,
                out_dir=out_dir,
                multiclip=is_multiclip,
            )
            _director_join_title_card_segments(
                [*opening_paths, master_path, *end_paths],
                wrapped_path,
                preserve_embedded_audio=base_has_audio,
                cache_dir=cache_dir,
                abort_callback=abort_callback,
            )
            source_files = [*source_files, *opening_paths, *end_paths]
            master_path = wrapped_path

        final_name = os.path.basename(master_path)
        replaced = False
        updated = []
        for filename in results:
            if filename == master_name or (
                not replaced
                and os.path.abspath(os.path.join(out_dir, filename)) == os.path.abspath(
                    os.path.join(out_dir, master_name)
                )
            ):
                updated.append(final_name)
                replaced = True
            else:
                updated.append(filename)
        if not replaced:
            updated.append(final_name)
        _write_director_title_card_manifest(
            master_path,
            pid=pid,
            params=params,
            cards=cards,
            source_files=source_files,
        )
        with _pipeline_lock:
            record = _pipelines.get(pid)
            if record is not None:
                record["_director_title_card_artifacts"] = [
                    {
                        "role": card["role"],
                        "path": os.path.relpath(item["asset_path"], out_dir).replace(os.sep, "/"),
                        **({"after_clip": card["after_clip"]} if "after_clip" in card else {}),
                    }
                    for card, item in zip(cards, rendered)
                ]
        clip_output_files = getattr(output_files, "clip_output_files", None)
        if isinstance(clip_output_files, dict) and clip_output_files:
            return _DirectorOutputs(updated, clip_output_files)
        return updated
    except Exception as error:
        if not advisory:
            raise
        print(
            f"[Pipeline {pid}] Optional planner title cards were skipped: {error}"
        )
        return output_files or []


def director_music_clip_limits(params: dict, model_def: Optional[dict] = None) -> dict:
    from services.director_music_timing import resolve_clip_limits
    video_model = params.get("video_model") or "ltx2_22B_distilled_1_1"
    if model_def is None:
        getter = getattr(_wgp, "get_model_def", None)
        model_def = getter(video_model) if callable(getter) else {}
    profile = _director_video_execution_profile(params)
    saved_limits = profile.get("music_clip_limits") if profile else None
    if saved_limits and saved_limits.get("auto") == (params.get("director_music_clip_seconds") is None):
        # The execution profile's effective cap already includes this setting.
        # Keep the original hardware recommendation for saved projects.
        profile = {**profile, "effective_max_frames": profile.get("manual_max_frames") or saved_limits["recommended_frames"]}
    if not profile:
        profile = build_director_video_execution_profile(
            video_model, model_def, params.get("video_params") or {}, _director_hardware_snapshot(),
            manual_max_frames=params.get("director_max_shot_frames"),
        )
    return resolve_clip_limits(model_def or {}, params.get("director_music_clip_seconds"), profile)


def _music_video_max_shot_frames(params: dict, model_def: Optional[dict], *, pipeline_type: str) -> Optional[int]:
    if pipeline_type == "music_video" and "director_music_clip_seconds" in params:
        return director_music_clip_limits(params, model_def)["max_frames"]
    return _ltx25_music_video_max_shot_frames(params, model_def, pipeline_type=pipeline_type)


def _ltx25_music_video_max_shot_frames(
    params: dict,
    model_def: Optional[dict],
    *,
    pipeline_type: str,
) -> Optional[int]:
    """Use one native LTX-2.5 pass per vocal-performance Director shot.

    LTX-2.5 can technically continue a much longer clip with rolling windows,
    but a mouth trajectory that misses the soundtrack in an early pass tends
    to deteriorate for the remainder of a 20-30 second shot. Music videos are
    editorial by nature, so plan independent shots at the model's native
    window length (currently about ten seconds) and give every shot its exact
    soundtrack slice instead of accumulating that visual error.
    """

    video_model = str(params.get("video_model") or "")
    audio_path = str(params.get("audio_path") or "").strip()
    if (
        pipeline_type != "music_video"
        or not audio_path
        or not _is_ltx25_model(video_model, model_def)
        or not _director_requests_vocal_performance(params)
    ):
        return None

    defaults = (model_def or {}).get("sliding_window_defaults") or {}
    minimum = max(1, int((model_def or {}).get("frames_minimum") or 17))
    step = max(1, int((model_def or {}).get("frames_steps") or 8))
    requested = int(defaults.get("window_default") or round(10 * 24))
    maximum = int(defaults.get("window_max") or requested)
    requested = min(maximum, max(minimum, requested))
    # Snap to the same minimum+n*step lattice used by the model runtime while
    # never rounding above a model-published maximum.
    valid = list(range(minimum, maximum + 1, step)) or [minimum]
    return min(valid, key=lambda value: (abs(value - requested), value))


def _ltx25_vocal_conditioning_path(
    params: dict,
    model_def: Optional[dict],
    *,
    pipeline_type: str,
) -> Optional[str]:
    """Find Audio Analysis' reusable vocal stem for LTX-2.5 Director."""

    video_model = str(params.get("video_model") or "")
    audio_path = str(params.get("audio_path") or "").strip()
    if (
        pipeline_type != "music_video"
        or not audio_path
        or not _is_ltx25_model(video_model, model_def)
        or not _director_requests_vocal_performance(params)
    ):
        return None

    candidates: list[str] = []
    stem, _ = os.path.splitext(os.path.basename(audio_path))
    if stem:
        candidates.append(
            os.path.join(
                os.path.dirname(audio_path),
                "vocals",
                f"{stem}_vocals.wav",
            )
        )
    candidates.append(str(params.get("audio_vocals_path") or "").strip())
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def _normalize_director_media_strengths(
    params: dict,
    *,
    model_def: Optional[dict] = None,
) -> bool:
    """Lock fixed-strength Director models, including older saved projects."""

    video_model = params.get("video_model") or "ltx2_22B_distilled_1_1"
    if model_def is None:
        getter = getattr(_wgp, "get_model_def", None)
        model_def = getter(video_model) if callable(getter) else {}
    if not _director_uses_fixed_media_strength(video_model, model_def):
        return False
    video_params = dict(params.get("video_params") or {})
    video_params["input_video_strength"] = 1.0
    params["video_params"] = video_params
    params["audio_scale"] = 1.0
    return True


def _resolve_director_h3_text_encoder(
    video_model: str,
    model_def: dict,
    video_params: dict,
    hardware: dict,
    *,
    requested: object = None,
) -> Optional[str]:
    """Validate an explicit H3 encoder or mirror Studio's hardware default."""

    variants = model_def.get("minimax_h3_text_encoder_variants") or {}
    if not variants:
        return None

    explicit = video_params.get("minimax_h3_text_encoder")
    if explicit is None or not str(explicit).strip():
        explicit = requested
    if explicit is not None and str(explicit).strip():
        selected = str(explicit).strip()
        if selected not in variants:
            raise ValueError(
                f"Unknown MiniMax H3 text encoder '{selected}'. "
                f"Choose one of: {', '.join(variants)}."
            )
        return selected

    fallback = str(
        model_def.get("minimax_h3_text_encoder_default") or "nvfp4_awq"
    )
    selected = None
    try:
        base_type = _wgp.get_base_model_type(video_model)
        handler = _wgp.get_model_handler(base_type)
        recommender = getattr(handler, "recommend_text_encoder", None)
        if callable(recommender):
            selected = recommender(hardware, model_def)
    except Exception as error:
        print(
            "[Director] Hardware-aware H3 encoder recommendation failed: "
            f"{error}"
        )
    if selected in variants:
        return selected
    return fallback if fallback in variants else next(iter(variants))


def _create_director_video_execution_profile(
    params: dict,
    *,
    model_def: Optional[dict] = None,
    hardware: Optional[dict] = None,
) -> dict:
    """Build a trusted profile and normalize the submitted video canvas."""

    video_model = params.get("video_model") or "ltx2_22B_distilled_1_1"
    if model_def is None:
        getter = getattr(_wgp, "get_model_def", None)
        model_def = getter(video_model) if callable(getter) else {}
    model_def = dict(model_def or {})
    _normalize_director_media_strengths(params, model_def=model_def)
    video_params = dict(params.get("video_params") or {})
    video_loras = dict(params.get("video_loras") or {})
    default_turbo = model_def.get("minimax_h3_default_turbo_preset")
    if default_turbo:
        # A community checkpoint may recommend its own accelerator. Preserve
        # an explicit opt-out and persist the recipe in the project so child
        # jobs and regeneration use the same settings.
        video_params.setdefault("minimax_h3_turbo_mode", True)
        if not video_params.get("minimax_h3_turbo_preset"):
            video_params["minimax_h3_turbo_preset"] = default_turbo
    profile_inputs = {
        **video_params,
        "activated_loras": video_loras.get("activated_loras", []) or [],
    }
    execution_hardware = (
        hardware if hardware is not None else _director_hardware_snapshot()
    )
    profile = build_director_video_execution_profile(
        video_model,
        model_def,
        profile_inputs,
        execution_hardware,
        manual_max_frames=params.get("director_max_shot_frames"),
        resolution_preset=params.get("director_resolution_preset", ""),
        aspect_ratio=params.get("director_aspect_ratio", ""),
    )
    if profile.get("is_minimax_h3"):
        text_encoder = _resolve_director_h3_text_encoder(
            video_model,
            model_def,
            video_params,
            execution_hardware,
            requested=params.get("minimax_h3_text_encoder"),
        )
        if text_encoder:
            video_params["minimax_h3_text_encoder"] = text_encoder
            profile["minimax_h3_text_encoder"] = text_encoder
        video_vae = video_params.get("minimax_h3_video_vae")
        if video_vae:
            profile["minimax_h3_video_vae"] = video_vae
    normalized_resolution = profile.get("normalized_resolution")
    if normalized_resolution:
        video_params["resolution"] = normalized_resolution
    if profile.get("turbo_mode"):
        from models.minimax_h3.turbo import (
            minimax_h3_adapter_workflow,
            minimax_h3_turbo_preset,
        )

        workflow = minimax_h3_adapter_workflow(model_def)
        turbo_preset = minimax_h3_turbo_preset(
            video_params.get("minimax_h3_turbo_preset"),
            workflow=workflow,
            full_checkpoint=bool(
                model_def.get("minimax_h3_full_checkpoint", False)
            ),
        )
        video_params["minimax_h3_turbo_preset"] = turbo_preset["id"]
        video_params["num_inference_steps"] = int(turbo_preset["steps"])
        profile["turbo_preset"] = turbo_preset["id"]
    if params.get("pipeline_type") == "music_video" and "director_music_clip_seconds" in params:
        from services.director_music_timing import resolve_clip_limits
        limits = resolve_clip_limits(model_def, params.get("director_music_clip_seconds"), profile)
        profile["music_clip_limits"] = limits
        profile["effective_max_frames"] = limits["max_frames"]
        profile["effective_max_seconds"] = limits["max_seconds"]
        if not limits["auto"]:
            profile["manual_override"] = True
    params["video_params"] = video_params
    params["_director_video_execution_profile"] = profile
    return profile


def _director_video_execution_profile(params: dict) -> dict:
    profile = params.get("_director_video_execution_profile")
    return dict(profile) if isinstance(profile, dict) else {}


def _apply_director_h3_optimizations(
    gen_params: dict,
    video_params: dict,
    execution_profile: dict,
) -> None:
    """Copy Director's saved H3 optimization contract to one child job.

    Initial generation, Dashboard regeneration, repair, and resume all pass
    through this helper so a saved project cannot silently lose its encoder,
    Turbo, sparse attention, or First Block Cache settings.
    """

    if not execution_profile.get("is_minimax_h3"):
        return

    gen_params["_director_video_execution_profile"] = execution_profile
    gen_params["minimax_h3_experimental_loras"] = (
        video_params.get("minimax_h3_experimental_loras") is True
    )
    text_encoder = (
        execution_profile.get("minimax_h3_text_encoder")
        or video_params.get("minimax_h3_text_encoder")
    )
    if text_encoder:
        gen_params["minimax_h3_text_encoder"] = text_encoder
    video_vae = (
        execution_profile.get("minimax_h3_video_vae")
        or video_params.get("minimax_h3_video_vae")
    )
    if video_vae:
        gen_params["minimax_h3_video_vae"] = video_vae
    turbo_enabled = video_params.get("minimax_h3_turbo_mode") is True
    gen_params["minimax_h3_turbo_mode"] = turbo_enabled
    turbo_preset = str(
        video_params.get("minimax_h3_turbo_preset") or ""
    ).strip()
    if turbo_enabled and turbo_preset:
        gen_params["minimax_h3_turbo_preset"] = turbo_preset

    requested_attention = str(
        video_params.get("override_attention") or ""
    ).strip().lower()
    if requested_attention in {"sol", "sol3", "sla", "veda", "sdpa"}:
        supported_modes = getattr(
            _wgp, "override_attention_modes_supported", None
        )
        # Keep explicit sparse intent: WGP reports SLA's dense fallback or
        # rejects unsupported Veda before loading weights.
        if (
            requested_attention in {"sla", "veda", "sdpa"}
            or supported_modes is None
            or requested_attention in supported_modes
        ):
            gen_params["override_attention"] = requested_attention
        else:
            print(
                f"[Director] Saved H3 {requested_attention} setting is unavailable in "
                "this runtime; using the default attention backend."
            )

    if video_params.get("skip_steps_cache_type") == "first_block":
        gen_params["skip_steps_cache_type"] = "first_block"
        try:
            cache_multiplier = float(
                video_params.get("skip_steps_multiplier", 0.08)
            )
        except (TypeError, ValueError):
            cache_multiplier = 0.08
        gen_params["skip_steps_multiplier"] = min(
            1.0, max(0.0, cache_multiplier)
        )
        try:
            cache_warmup = int(
                video_params.get("skip_steps_start_step_perc", 25)
            )
        except (TypeError, ValueError):
            cache_warmup = 25
        gen_params["skip_steps_start_step_perc"] = min(
            100, max(0, cache_warmup)
        )


def _director_effective_max_frames(
    params: dict,
    model_def: dict,
) -> int:
    profile = _director_video_execution_profile(params)
    value = profile.get("effective_max_frames")
    if value is None:
        value = model_def.get("frames_maximum") or 345
    return int(value)


def prepare_director_timeline(
    params: dict, clip_plans: list, planned_clips: list, *, repair_review_only: bool = False,
):
    """Share native shot boundaries between analysis, review, and rendering.

    Seconds remain authoritative when the source analysis used another FPS.
    Reviewed native shots are returned unchanged; overlong sections are split,
    never clamped to one window (which used to shorten the entire song).
    """
    from services.director_music_timing import music_cut_frame_bounds, restore_legacy_music_cuts

    video_model = str(params.get("video_model") or "")
    getter = getattr(_wgp, "get_model_def", None)
    model_def = (getter(video_model) if video_model and callable(getter) else {}) or {}
    strategy = video_strategy(model_def)
    pipeline_type = params.get("pipeline_type") or params.get("skill_type") or "music_video"
    ltx_max = _music_video_max_shot_frames(
        params, model_def, pipeline_type=pipeline_type,
    )
    if not planned_clips or (strategy not in {BOUNDED_START_END, OMNI_REFERENCE} and ltx_max is None):
        return clip_plans, planned_clips
    fps = float(model_def.get("fps") or 24)
    minimum = int(model_def.get("frames_minimum") or 1)
    step = int(model_def.get("frames_steps") or 1)
    maximum = ltx_max if ltx_max is not None else _director_effective_max_frames(params, model_def)
    maximum = minimum + max(0, (maximum - minimum) // step) * step
    exact_music = pipeline_type == "music_video" and all(
        isinstance(clip, dict) and clip.get("music_timing_version") == 1
        for clip in planned_clips
    )
    restored = restore_legacy_music_cuts(planned_clips, fps=fps) if exact_music else planned_clips
    repaired_review = restored is not planned_clips
    if repair_review_only and not repaired_review:
        return clip_plans, planned_clips
    planned_clips = restored

    already_native = len(clip_plans) == len(planned_clips) and not repaired_review
    for index, clip in enumerate(planned_clips):
        duration = float(clip.get("duration_sec") or (clip.get("end", 0) - clip.get("start", 0)))
        frames = round(duration * fps)
        native = clip.get("duration_frames")
        if exact_music:
            start, end = music_cut_frame_bounds(
                clip, fps=fps, last_clip=index == len(planned_clips) - 1,
            )
            timing_matches = (
                0 < end - start == frames == clip.get("output_frames")
                and type(native) is int
                and frames <= native
                and math.isclose(float(clip["start"]) * fps, start, abs_tol=1e-4)
                and math.isclose(float(clip["end"]) * fps, end, abs_tol=1e-4)
            )
        else:
            timing_matches = native == frames
            native = frames
        already_native = already_native and (
            timing_matches
            and minimum <= native <= maximum and (native - minimum) % step == 0
            and abs(duration * fps - frames) < 0.01
        )
    if already_native:
        return clip_plans, planned_clips
    return adapt_bounded_timeline(
        clip_plans, planned_clips, fps=fps, minimum_frames=minimum,
        maximum_frames=maximum, frame_step=step,
        cover_source_duration=pipeline_type == "music_video",
    )


def _saved_director_video_execution_profile(
    state: dict,
    *,
    model_def: Optional[dict] = None,
) -> dict:
    """Read a saved profile, deriving one for projects created before it."""

    saved = state.get("video_execution_profile")
    snapshot = state.get("_params_snapshot") or {}
    if not isinstance(saved, dict):
        saved = snapshot.get("_director_video_execution_profile")
    if isinstance(saved, dict) and saved.get("effective_max_frames"):
        profile = dict(saved)
        if profile.get("is_minimax_h3"):
            params = dict(snapshot)
            video_model = (
                params.get("video_model")
                or state.get("video_model")
                or profile.get("model_type")
            )
            if model_def is None:
                getter = getattr(_wgp, "get_model_def", None)
                model_def = getter(video_model) if callable(getter) else {}
            video_params = dict(
                state.get("video_params")
                or params.get("video_params")
                or {}
            )
            saved_choice = profile.get("minimax_h3_text_encoder")
            text_encoder = _resolve_director_h3_text_encoder(
                video_model,
                dict(model_def or {}),
                {} if saved_choice else video_params,
                _director_hardware_snapshot(),
                requested=(saved_choice or params.get("minimax_h3_text_encoder")),
            )
            if text_encoder:
                profile["minimax_h3_text_encoder"] = text_encoder
        return profile

    params = dict(snapshot)
    params.setdefault("video_model", state.get("video_model"))
    params["video_params"] = dict(
        state.get("video_params") or params.get("video_params") or {}
    )
    params["video_loras"] = dict(
        state.get("video_loras") or params.get("video_loras") or {}
    )
    return _create_director_video_execution_profile(
        params,
        model_def=model_def,
    )


def _validate_saved_profile_for_current_hardware(
    state: dict,
    profile: dict,
    model_def: dict,
    frame_values,
) -> None:
    """Reject an auto-planned H3 shot that is unsafe on the current GPU.

    The saved profile remains the reproducibility contract when a project is
    moved to a larger card.  On a smaller card, however, forcing that old pass
    size would either OOM or invite the generic runtime to split a prompt that
    Director did not pace as sliding windows.  An explicit manual override is
    still honored because the user already opted out of Auto's guardrail.
    """

    if (
        not profile.get("is_minimax_h3")
        or profile.get("manual_override")
    ):
        return

    snapshot = dict(state.get("_params_snapshot") or {})
    snapshot["video_model"] = (
        snapshot.get("video_model")
        or state.get("video_model")
        or profile.get("model_type")
    )
    snapshot["video_params"] = dict(
        state.get("video_params") or snapshot.get("video_params") or {}
    )
    saved_resolution = profile.get("normalized_resolution")
    if saved_resolution:
        snapshot["video_params"]["resolution"] = saved_resolution
    snapshot["video_loras"] = dict(
        state.get("video_loras") or snapshot.get("video_loras") or {}
    )
    snapshot.pop("director_max_shot_frames", None)
    snapshot.pop("_director_video_execution_profile", None)
    current_profile = _create_director_video_execution_profile(
        snapshot,
        model_def=model_def,
    )
    current_maximum = current_profile.get("effective_max_frames")
    saved_maximum = profile.get("effective_max_frames")
    if current_maximum is None or saved_maximum is None:
        return
    current_maximum = int(current_maximum)
    saved_maximum = int(saved_maximum)
    if current_maximum >= saved_maximum:
        return

    for index, frames in enumerate(frame_values):
        if frames is None:
            continue
        if int(frames) > current_maximum:
            fps = float(profile.get("fps") or 24)
            raise ValueError(
                f"Saved Director shot {index + 1} requires {int(frames)} "
                f"frames, but Auto allows one {current_maximum}-frame "
                f"({current_maximum / fps:.2f}s) H3 pass at "
                f"{saved_resolution or 'this resolution'} on the current "
                "GPU. Re-plan at a lower resolution, or explicitly use a "
                "manual maximum shot override if you want to try it."
            )


def _prepare_director_generation_params(params: dict) -> None:
    """Apply Director-only H3 guarantees before publishing a child job."""

    from services.enhance_guides import model_architecture

    model_type = str(params.get("model_type") or "")
    if not model_architecture(model_type).lower().startswith("minimax_h3"):
        return
    profile = params.get("_director_video_execution_profile")
    if isinstance(profile, dict):
        frame_values = params.get("per_clip_frames")
        frame_label = "Director shot"
        if not isinstance(frame_values, (list, tuple)):
            if params.get("minimax_h3_multi_window") is True:
                # A seamless child spans the full timeline. Only its native
                # inference window must fit the saved frame lattice and cap;
                # overlap and the final trimmed tail need not align the total.
                frame_values = [params.get("sliding_window_size")]
                frame_label = "Director window"
            else:
                frame_values = [params.get("video_length")]
        for index, frames in enumerate(frame_values):
            validate_director_execution_frames(
                profile,
                frames,
                label=f"{frame_label} {index + 1}",
            )
        # Director has already planned each H3 shot or continuation window
        # against the saved hardware profile. Keep the native pass size so
        # runtime policy cannot silently change the planned prompt boundaries.
        params["sliding_window_memory_override"] = True

    getter = getattr(_wgp, "get_model_def", None)
    model_def = (getter(model_type) or {}) if callable(getter) else {}
    if model_def.get("minimax_h3_fused_turbo") and params.get("self_refiner_setting"):
        params["sample_solver"] = "euler"
    ptd_refasymopd = model_def.get(
        "minimax_h3_ptd_refasymopd", model_def.get("ptd", False),
    ) is True
    if ptd_refasymopd:
        from models.minimax_h3.ptd import PTD_NUM_STEPS

        # Saved Director jobs can retain ordinary H3 or HyperFlow values after
        # a model switch. Restore PTD's checkpoint-owned recipe for each child
        # submission, including resumed projects and retries.
        params.update({
            "num_inference_steps": PTD_NUM_STEPS,
            "sample_solver": "euler",
            "guidance_phases": 1,
            "guidance_scale": 1.0,
            "flow_shift": 12.0,
            "audio_flow_shift": 3.0,
            "denoising_strength": 1.0,
            "skip_steps_cache_type": "",
        })
    elif model_def.get("minimax_h3_hyperflow_flash"):
        from models.minimax_h3.hyperflow_flash import apply_flash_sampling_defaults

        # Director projects may retain Studio-independent or previous-model
        # defaults. Rebuild checkpoint-owned settings for every child job,
        # including a retry after restoring the project from disk.
        apply_flash_sampling_defaults(params)
    elif params.get("minimax_h3_turbo_mode") is True:
        from models.minimax_h3.turbo import (
            minimax_h3_adapter_workflow,
            normalize_minimax_h3_turbo_request,
        )

        normalize_minimax_h3_turbo_request(
            params,
            model_def=model_def,
            full_checkpoint=bool(
                (model_def or {}).get("minimax_h3_full_checkpoint", False)
            ),
            workflow=minimax_h3_adapter_workflow(model_def),
        )


class _RepairCancelledError(RuntimeError):
    """Internal control-flow exception for a server-owned repair batch."""


def _director_model_assessment(model_type: str) -> tuple[dict, dict] | None:
    """Resolve one model and its Director capability assessment.

    Model-free unit tests inject a deliberately tiny ``_wgp`` stub.  Runtime
    always supplies ``get_model_def``; returning ``None`` for those stubs keeps
    unrelated pipeline lifecycle tests isolated from the model registry.
    """
    getter = getattr(_wgp, "get_model_def", None)
    if not callable(getter):
        return None
    model_def = getter(model_type)
    if not model_def:
        raise DirectorModelCompatibilityError(
            f"Director model '{model_type}' is not available. Choose another model.",
        )
    family_getter = getattr(_wgp, "get_model_family", None)
    architecture_getter = getattr(_wgp, "get_base_model_type", None)
    try:
        family = family_getter(model_type, for_ui=True) if callable(family_getter) else ""
    except Exception:
        family = ""
    try:
        architecture = architecture_getter(model_type) if callable(architecture_getter) else ""
    except Exception:
        architecture = ""
    return model_def, assess_director_model(
        model_type,
        model_def,
        family=family,
        architecture=architecture,
    )


def _director_visual_reference_paths(params: dict) -> list[str]:
    """Return user-supplied visual references in stable manifest order."""

    paths: list[str] = []
    omni_references = params.get("minimax_h3_references")
    if isinstance(omni_references, list):
        for reference in omni_references:
            if not isinstance(reference, dict):
                continue
            kind = str(
                reference.get("type") or reference.get("kind") or ""
            ).strip().lower()
            if kind not in {"image", "video"}:
                continue
            candidate = str(reference.get("path") or "").strip()
            if candidate:
                paths.append(candidate)
    primary = str(params.get("reference_image_path") or "").strip()
    if primary:
        paths.append(primary)
    for key in ("character_ref_paths", "location_ref_paths"):
        for value in params.get(key) or []:
            candidate = str(value or "").strip()
            if candidate:
                paths.append(candidate)
    return paths


def _director_has_visual_references(
    params: dict,
    *,
    existing_only: bool = False,
) -> bool:
    paths = _director_visual_reference_paths(params)
    if not existing_only:
        return bool(paths)
    return any(os.path.isfile(path) for path in paths)


def _director_apply_omni_drive_audio(params: dict) -> None:
    """Route Director's explicit Omni performance reference as target audio.

    Ref2VA audio references are otherwise creative conditioning. The UI's
    ``drive`` intent promises the exact waveform/timeline, so it must enter the
    same ``audio_path`` route used by Director's uploaded soundtrack and must
    not remain packed inside the creative Omni reference sequence.
    """

    from services.enhance_guides import model_architecture

    model_type = model_architecture(str(params.get("video_model") or "").strip()).lower()
    references = params.get("minimax_h3_references")
    if not model_type.startswith("minimax_h3_ref2va") or not isinstance(
        references, list
    ):
        return
    from services.h3_reference_audio import measure_video_audio_metadata
    references = measure_video_audio_metadata(references)
    params["minimax_h3_references"] = references
    _runtime, drive_path, _ordinal = split_exact_drive_audio_reference(
        references
    )
    if not drive_path:
        return
    previous_audio = str(params.get("audio_path") or "").strip()
    if previous_audio:
        previous_real = os.path.normcase(os.path.abspath(previous_audio))
        drive_real = os.path.normcase(os.path.abspath(drive_path))
        if previous_real != drive_real:
            # A vocal stem extracted from a different source track must never
            # condition mouth motion after the exact driver is replaced.
            params.pop("audio_vocals_path", None)
    params["audio_path"] = drive_path
    params["_director_omni_drive_audio"] = True


def _director_effective_shot_image_policy(params: dict) -> str:
    """Return a resolved policy, retaining generated images as legacy default."""

    saved = str(params.get("_director_shot_image_policy") or "").strip()
    if saved in SHOT_IMAGE_POLICIES:
        return saved

    # Fresh API submissions are resolved in start_pipeline. Calls that bypass
    # it (old saved projects and isolated tests) must keep Director's historic
    # required-image behavior rather than silently changing semantics.
    return SHOT_IMAGE_GENERATE


def _resolve_fresh_shot_image_policy(params: dict) -> str:
    """Resolve a new submission against the selected video's capabilities."""

    getter = getattr(_wgp, "get_model_def", None)
    if not callable(getter):
        return SHOT_IMAGE_GENERATE
    video_model = params.get("video_model") or "ltx2_22B_distilled_1_1"
    model_def = getter(video_model) or {}
    return resolve_shot_image_policy(
        model_def,
        params.get("shot_image_guidance"),
        has_visual_references=_director_has_visual_references(params),
    )


def _saved_pipeline_shot_image_policy(state: dict) -> str:
    """Read a persisted policy; pre-feature projects required start images."""

    saved = str(state.get("shot_image_policy") or "").strip()
    if saved in SHOT_IMAGE_POLICIES:
        return saved
    snapshot = state.get("_params_snapshot") or {}
    saved = str(snapshot.get("_director_shot_image_policy") or "").strip()
    if saved in SHOT_IMAGE_POLICIES:
        return saved
    return SHOT_IMAGE_GENERATE


def _validate_director_models(
    params: dict,
    *,
    stages: tuple[str, ...] = ("image", "video"),
) -> None:
    """Reject model/workflow combinations Director cannot drive safely."""
    registry_methods = (
        "get_model_def",
        "get_model_family",
        "get_base_model_type",
    )
    if not all(callable(getattr(_wgp, name, None)) for name in registry_methods):
        return

    effective_policy = _director_effective_shot_image_policy(params)
    # A direct image rerun still needs a valid image model. During a complete
    # pipeline, however, prompt-only/direct-reference projects have no image
    # stage and should not be blocked by an irrelevant image selector.
    validate_image_stage = "image" in stages and (
        "video" not in stages or shot_images_required(effective_policy)
    )
    if validate_image_stage:
        image_model = params.get("image_model") or "flux2_klein_9b"
        resolved = _director_model_assessment(image_model)
        if resolved is not None:
            model_def, assessment = resolved
            capability = assessment["image"]
            if not capability["compatible"]:
                name = model_def.get("name", image_model)
                raise DirectorModelCompatibilityError(
                    f"{name} cannot be used as Director's image model: "
                    f"{capability['reason']} Choose a reference-editing image model.",
                )

    if "video" not in stages:
        return

    pipeline_type = params.get("pipeline_type") or "music_video"
    if pipeline_type not in DIRECTOR_PIPELINE_TYPES:
        raise DirectorModelCompatibilityError(
            f"Unknown Director workflow '{pipeline_type}'.",
        )
    video_model = params.get("video_model") or "ltx2_22B_distilled_1_1"
    resolved = _director_model_assessment(video_model)
    if resolved is None:
        return
    model_def, assessment = resolved
    capability = assessment["video"][pipeline_type]
    name = model_def.get("name", video_model)
    workflow_labels = {
        "music_video": "Music Video",
        "short_film_audio": "audio-driven Short Film",
        "short_film_story": "story-driven Short Film",
    }
    if not capability["compatible"]:
        raise DirectorModelCompatibilityError(
            f"{name} cannot be used for Director {workflow_labels[pipeline_type]}: "
            f"{capability['reason']} Choose a compatible video model.",
        )
    if params.get("seamless"):
        seamless = assessment["video"]["seamless"]
        if not seamless["compatible"]:
            raise DirectorModelCompatibilityError(
                f"{name} cannot be used with Director Seamless: "
                f"{seamless['reason']} Turn off Seamless or choose another model.",
            )
    if params.get("voice_reference") and not assessment["supports_voice_reference"]:
        raise DirectorModelCompatibilityError(
            f"{name} does not support Director Voice Reference. "
            "Remove the voice reference or choose LTX-2 or MiniMax H3 Omni Reference.",
        )
    prepared_images = params.get("prepared_clip_image_paths")
    if not isinstance(prepared_images, list):
        prepared_images = []
    if (
        effective_policy == SHOT_IMAGES_DIRECT_REFERENCES
        and not _director_has_visual_references(params, existing_only=True)
        and not any(
            isinstance(path, str) and os.path.isfile(path)
            for path in prepared_images
        )
    ):
        raise DirectorModelCompatibilityError(
            f"{name} needs at least one valid image or video reference when "
            "Director uses references directly. Add an Omni visual reference, "
            "choose Generate shot images, or use MiniMax H3 FL2VA."
        )


def _director_params_from_saved_state(state: dict) -> dict:
    """Reconstruct compatibility-relevant params from a saved pipeline."""
    params = dict(state.get("_params_snapshot") or {})
    for key in (
        "pipeline_type",
        "seamless",
        "image_model",
        "video_model",
    ):
        if state.get(key) is not None:
            params[key] = state[key]
    params["_director_shot_image_policy"] = (
        _saved_pipeline_shot_image_policy(state)
    )
    profile = state.get("video_execution_profile")
    if isinstance(profile, dict):
        params["_director_video_execution_profile"] = profile
    return params


def _director_image_prompt_type(model_type: str, refs: list[str]) -> str:
    """Use the selected editor's reference format; anchors use plain T2I."""
    if not refs:
        return ""
    resolved = _director_model_assessment(model_type)
    # Model-free callers historically use the main-image editor contract.
    return resolved[1]["image_reference_mode"] if resolved is not None else "KI"


def _limit_director_image_refs(
    model_type: str,
    refs: list[str],
    *,
    pid: str,
) -> list[str]:
    """Honor a compatible editor's reference limit, preserving source first."""
    try:
        resolved = _director_model_assessment(model_type)
    except DirectorModelCompatibilityError:
        return refs
    if resolved is None:
        return refs
    _, assessment = resolved
    maximum = assessment.get("max_image_refs")
    if not isinstance(maximum, int) or maximum <= 0 or len(refs) <= maximum:
        return refs
    print(
        f"[Pipeline {pid}] {model_type} accepts {maximum} image reference(s); "
        f"using the source plus the first {max(0, maximum - 1)} supplemental "
        f"reference(s) and skipping {len(refs) - maximum}.",
    )
    return refs[:maximum]


def _has_runtime_model_registry() -> bool:
    return all(
        callable(getattr(_wgp, name, None))
        for name in (
            "get_model_def",
            "get_model_family",
            "get_base_model_type",
        )
    )


def _director_supports_frame_injection(model_type: str) -> bool:
    """Whether Director may generate and submit intermediate keyframes."""
    # Preserve isolation for model-free unit tests. Runtime always has the
    # complete registry and therefore takes the explicit capability path.
    if not _has_runtime_model_registry():
        return True
    try:
        model_def = _wgp.get_model_def(model_type) or {}
    except Exception:
        return False
    return bool(model_def.get("custom_frames_injection"))


def _director_native_window_frames(
    model_type: str,
    model_def: dict,
    *,
    fps: float,
    min_frames: int,
    latent_size: int,
) -> int | None:
    """Resolve the selected model's trained/default rolling-window length."""
    if not _has_runtime_model_registry():
        return None

    sources: list[dict] = []
    defaults_getter = getattr(_wgp, "get_default_settings", None)
    if callable(defaults_getter):
        try:
            defaults = defaults_getter(model_type)
            if isinstance(defaults, dict):
                sources.append(defaults)
        except Exception:
            pass
    settings = model_def.get("settings")
    if isinstance(settings, dict):
        sources.append(settings)

    candidate = None
    for source in sources:
        for key in ("sliding_window_size", "video_length"):
            try:
                value = float(source.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0:
                candidate = round(value)
                break
        if candidate is not None:
            break

    # Wan/LTX-V definitions without an explicit default are trained around a
    # short native shot. Five seconds is the safe generic window; models with
    # longer native contexts (LTX-2, Ovi 10s, LongCat, Hunyuan) publish theirs.
    if candidate is None:
        candidate = round(5 * fps)

    latent_size = max(1, int(latent_size or 1))
    min_frames = max(1, int(min_frames or 1))
    return max(
        ((max(1, int(candidate)) - 1) // latent_size) * latent_size + 1,
        min_frames,
    )


def _claim_pipeline_operation_locked(pid: str) -> bool:
    """Reserve a terminal pipeline while ``_pipeline_lock`` is held."""
    if (
        pid in _pipeline_threads
        or bool(_pipeline_child_jobs.get(pid))
        or pid in _pipeline_starting
        or pid in _pipeline_operations
        or pid in _pipeline_deleting
        or _pipelines.get(pid, {}).get("status") in {
            "queued", "planning", "running", "paused",
        }
    ):
        return False
    _pipeline_operations.add(pid)
    return True


def _claim_pipeline_operation(pid: str) -> bool:
    """Reserve a terminal pipeline for one Dashboard mutation."""
    with _pipeline_lock:
        return _claim_pipeline_operation_locked(pid)


def _release_pipeline_operation(pid: str) -> None:
    with _pipeline_lock:
        _pipeline_operations.discard(pid)


def _claim_pipeline_delete(pid: str) -> bool:
    """Reserve deletion before taking the state-file lock."""
    with _pipeline_lock:
        pipeline = _pipelines.get(pid)
        if (
            pid in _pipeline_threads
            or bool(_pipeline_child_jobs.get(pid))
            or pid in _pipeline_starting
            or pid in _pipeline_operations
            or pid in _pipeline_deleting
            or (
                pipeline
                and pipeline.get("status") in {
                    "queued", "planning", "running", "paused",
                }
            )
        ):
            return False
        _pipeline_deleting.add(pid)
        return True


def _release_pipeline_delete(pid: str) -> None:
    with _pipeline_lock:
        _pipeline_deleting.discard(pid)


def _exclusive_pipeline_operation(function):
    """Keep delete/resume/live saves away from a Dashboard media mutation."""
    @wraps(function)
    def wrapped(out_dir: str, pid: str, *args, **kwargs):
        if not _claim_pipeline_operation(pid):
            raise PipelineBusyError(
                "Pipeline is still active; try again shortly.",
            )
        try:
            return function(out_dir, pid, *args, **kwargs)
        finally:
            _release_pipeline_operation(pid)
    return wrapped


# ── Reference art-style lock ────────────────────────────────────────────
# Flux Klein only honors a reference's art style when the MEDIUM IS NAMED
# AT THE START of the prompt ("Maintain the same black and white hand
# drawn art style. ..."). A trailing referential anchor ("...preserve the
# art style of the reference image") demonstrably does NOT hold it — the
# output comes back photorealistic. So the pipeline asks the vision LLM
# once per run to NAME the reference's medium concretely, and the phrase
# is prepended to every image prompt deterministically at generation time
# (instead of trusting the 4B planner to follow a guide rule, which it
# provably doesn't do reliably).

_STYLE_DESCRIBE_PROMPT = (
    "Name the visual medium and art style of this image in one short phrase "
    "of 3 to 8 words. Examples: 'black and white hand-drawn pencil sketch', "
    "'watercolor illustration', 'flat-color anime', 'oil painting', "
    "'photorealistic photograph'. Reply with ONLY the phrase, nothing else."
)


def _normalize_style_phrase(raw: str) -> str:
    """Reduce the vision LLM's style answer to a clean, prefix-able phrase.

    Returns "" for photographic references (photorealism is the image
    model's default — a prefix would add nothing) and for answers that
    don't look like a short phrase (refusals, prose, thinking spill).
    """
    s = (raw or "").strip()
    if not s:
        return ""
    s = s.splitlines()[0].strip()
    s = s.strip('"').strip("'").lstrip("-*# ").rstrip(".").strip()
    if not s or len(s) > 80:
        return ""
    low = s.lower()
    if "photo" in low or "realistic" in low:
        return ""
    # Avoid "...style art style" when composing the prefix sentence.
    for suffix in (" art style", " style"):
        if low.endswith(suffix):
            s = s[: -len(suffix)].strip()
            break
    # Mid-sentence position: "Maintain the same simple black line..." —
    # the vision model tends to capitalize its answer.
    if s and s[0].isupper() and (len(s) < 2 or not s[1].isupper()):
        s = s[0].lower() + s[1:]
    return s


def _style_prefix_for(style: str) -> str:
    """The exact lead sentence validated to hold Klein to a medium."""
    style = (style or "").strip()
    return f"Maintain the same {style} art style. " if style else ""


# Motion-photography effects have no place in a START-FRAME prompt — the
# frame must be sharp for the video model to animate from. The music-video
# planner still writes them ("A strong motion blur effect is present on
# the background...") because its energy-focused rules leak into image
# prompts, and Klein complies with an image-wrecking smear. Deterministic
# strip, same philosophy as the style prefix: don't trust the 4B.
_MOTION_EFFECT_RE = re.compile(
    r"motion[- ]?blur|speed[- ]?lines|long[- ]?exposure|camera shake|blur effect",
    re.IGNORECASE,
)


def _strip_motion_effects(prompt: str) -> str:
    """Drop sentences/clauses that request motion-photography effects."""
    if not prompt or not _MOTION_EFFECT_RE.search(prompt):
        return prompt
    parts = re.split(r"(?<=[.;!?])\s+", prompt)
    kept = [s for s in parts if not _MOTION_EFFECT_RE.search(s)]
    cleaned = " ".join(kept).strip()
    return cleaned if cleaned else prompt

# ── Pipeline State Persistence ─────────────────────────────────────────────

PIPELINE_STATE_VERSION = 3
_PIPELINE_FILE_PREFIX = "_director_pipeline_"


def _write_pipeline_json_unlocked(filepath: str, state: dict) -> None:
    """Atomically replace one pipeline JSON file while its file lock is held."""
    temp_filepath = (
        f"{filepath}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        persisted_state = repair_payload(state)
        with open(temp_filepath, "w", encoding="utf-8") as handle:
            json.dump(
                persisted_state,
                handle,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        os.replace(temp_filepath, filepath)
    finally:
        if os.path.isfile(temp_filepath):
            try:
                os.remove(temp_filepath)
            except OSError:
                pass


def _map_completed_clip_videos(
    output_files: list[str], clip_count: int,
) -> list[Optional[str]]:
    """Map an unambiguous multi-clip output prefix to its planned clips."""
    if clip_count <= 0:
        return []
    video_exts = {".mp4", ".webm", ".mkv", ".mov"}
    clips = [
        filename for filename in output_files
        if os.path.splitext(filename)[1].lower() in video_exts
        and "_multiclip" not in os.path.splitext(filename)[0].lower()
    ]
    if not clips or len(clips) > clip_count:
        return []
    return clips + [None] * (clip_count - len(clips))


def _director_h3_frames_seamless_config(params: dict) -> Optional[dict]:
    """Return the model timing contract for a seamless H3 Frames render."""
    if not isinstance(params, dict) or not params.get("seamless", True):
        return None
    video_model = str(params.get("video_model") or "").strip()
    getter = getattr(_wgp, "get_model_def", None)
    if not video_model or not callable(getter):
        return None
    try:
        model_def = getter(video_model) or {}
    except Exception:
        return None
    if not isinstance(model_def, dict):
        return None
    architecture = str(model_def.get("architecture") or video_model).lower()
    if (
        not architecture.startswith("minimax_h3")
        or video_strategy(model_def) != BOUNDED_START_END
        or not supports_director_seamless(model_def)
    ):
        return None
    try:
        fps = float(model_def.get("fps") or params.get("fps") or 0)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fps) or fps <= 0:
        return None
    return {"video_model": video_model, "fps": fps}


def _director_h3_seamless_clip_spans(
    planned_clips: list[dict], fps: float,
) -> list[dict]:
    """Mirror the seamless render's exact per-shot frame accumulation."""
    if not isinstance(planned_clips, list) or not planned_clips:
        return []
    try:
        fps_value = float(fps)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(fps_value) or fps_value <= 0:
        return []

    spans = []
    cumulative_frames = 0
    for index, planned in enumerate(planned_clips):
        if not isinstance(planned, dict):
            return []
        try:
            duration = planned.get("duration_sec")
            if duration is None:
                duration = float(planned.get("end") or 0) - float(planned.get("start") or 0)
            duration = float(duration)
        except (TypeError, ValueError):
            duration = 0.0
        if not math.isfinite(duration) or duration <= 0:
            duration = 20.0
        frame_count = round(duration * fps_value)
        if planned.get("music_timing_version") == 1:
            output_frames = planned.get("output_frames")
            if (
                isinstance(output_frames, bool)
                or not isinstance(output_frames, int)
                or output_frames <= 0
                or frame_count != output_frames
            ):
                return []
            frame_count = output_frames
        if frame_count <= 0:
            return []
        start_frame = cumulative_frames
        cumulative_frames += frame_count
        spans.append({
            "clip_index": index,
            "start_frame": start_frame,
            "end_frame": cumulative_frames,
            "frame_count": frame_count,
            "fps": fps_value,
        })
    return spans


def _director_probe_video_timeline(path: str, ffprobe: str) -> Optional[dict]:
    """Count decoded video frames and read the exact stream frame rate."""
    try:
        result = subprocess.run(
            [
                ffprobe, "-v", "error", "-count_frames",
                "-show_entries",
                "stream=codec_type,nb_read_frames,avg_frame_rate,r_frame_rate",
                "-of", "json", path,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            return None
        streams = json.loads(result.stdout).get("streams") or []
        video = next(
            (item for item in streams if item.get("codec_type") == "video"),
            None,
        )
        if not isinstance(video, dict):
            return None
        frame_count = int(video.get("nb_read_frames"))
        rate = None
        for rate_text in (video.get("avg_frame_rate"), video.get("r_frame_rate")):
            try:
                candidate = Fraction(str(rate_text or "").strip())
            except (ValueError, ZeroDivisionError):
                continue
            if candidate > 0:
                rate = candidate
                break
        if frame_count <= 0 or rate is None:
            return None
        return {
            "frame_count": frame_count,
            "frame_rate": rate,
            "fps": float(rate),
            "has_audio": any(
                isinstance(item, dict) and item.get("codec_type") == "audio"
                for item in streams
            ),
        }
    except (
        OSError, subprocess.SubprocessError, ValueError, TypeError,
        ZeroDivisionError, json.JSONDecodeError,
    ):
        return None


def _retain_h3_seamless_clip_assets(
    *,
    pid: str,
    source_filename: str,
    planned_clips: list[dict],
    fps: float,
    out_dir: str,
) -> tuple[list[str], list[dict]]:
    """Extract verified frame-exact clip assets from a seamless H3 master."""
    spans = _director_h3_seamless_clip_spans(planned_clips, fps)
    if len(spans) < 2:
        raise ValueError("The saved Director plan has no multi-shot frame timeline.")
    if not isinstance(source_filename, str) or not source_filename:
        raise ValueError("The seamless H3 render did not return a master filename.")
    output_root = os.path.realpath(os.path.abspath(out_dir))
    source_path = os.path.realpath(
        source_filename if os.path.isabs(source_filename)
        else os.path.join(output_root, source_filename)
    )
    if (
        os.path.normcase(os.path.dirname(source_path))
        != os.path.normcase(output_root)
        or not os.path.isfile(source_path)
        or os.path.getsize(source_path) <= 0
    ):
        raise ValueError("The seamless H3 master is not a valid output-folder video.")

    ffmpeg, ffprobe = _director_media_tools()
    expected_fps = float(fps)
    total_frames = spans[-1]["end_frame"]
    source_timeline = _director_probe_video_timeline(source_path, ffprobe)
    if (
        not source_timeline
        or source_timeline["frame_count"] != total_frames
        or not math.isclose(
            source_timeline["fps"], expected_fps,
            rel_tol=1e-6, abs_tol=1e-3,
        )
    ):
        actual = (
            f"{source_timeline['frame_count']} frames at "
            f"{source_timeline['fps']:.6g} fps"
            if source_timeline else "an unreadable frame timeline"
        )
        raise ValueError(
            f"The seamless H3 master timeline does not match the saved plan "
            f"({total_frames} frames at {expected_fps:.6g} fps; found {actual})."
        )

    frame_rate = source_timeline["frame_rate"]
    rate_text = f"{frame_rate.numerator}/{frame_rate.denominator}"
    rate_expression = (
        f"N*{frame_rate.denominator}/({frame_rate.numerator}*TB)"
    )
    source_basename = os.path.basename(source_path)
    pid_token = re.sub(r"[^A-Za-z0-9_-]", "_", str(pid))[:32] or "director"
    asset_token = uuid.uuid4().hex[:10]
    pending = []
    installed = []
    staging = tempfile.TemporaryDirectory(
        prefix=".maestro-seamless-", dir=output_root, ignore_cleanup_errors=True,
    )
    try:
        for span in spans:
            index = span["clip_index"]
            filename = (
                f"_director_h3_{pid_token}_clip_{index + 1:02d}_"
                f"{asset_token}.mp4"
            )
            output_path = os.path.join(output_root, filename)
            temporary_path = os.path.join(
                staging.name,
                f"._director_h3_{pid_token}_clip_{index + 1:02d}_"
                f"{asset_token}.part.mp4",
            )
            pending.append((temporary_path, output_path, filename, span))

        # Bound the number of simultaneous encoders for long music videos.
        # The retained previews use H.264/AAC so they also play in Safari.
        batch_size = 4
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset:offset + batch_size]
            indices = [span["clip_index"] for _, _, _, span in batch]
            filters = [
                f"[0:v:0]split={len(batch)}"
                + "".join(f"[vsrc{index}]" for index in indices)
            ]
            if source_timeline["has_audio"]:
                filters.append(
                    f"[0:a:0]asplit={len(batch)}"
                    + "".join(f"[asrc{index}]" for index in indices)
                )
            command = [
                ffmpeg, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                "-filter_complex_threads", "2", "-i", source_path,
            ]
            output_options = []
            for temporary_path, _output_path, _filename, span in batch:
                index = span["clip_index"]
                filters.append(
                    f"[vsrc{index}]trim=start_frame={span['start_frame']}:"
                    f"end_frame={span['end_frame']},setpts={rate_expression}[v{index}]"
                )
                output_options.extend(["-map", f"[v{index}]"])
                if source_timeline["has_audio"]:
                    duration = span["frame_count"] / expected_fps
                    start = span["start_frame"] / expected_fps
                    filters.append(
                        f"[asrc{index}]atrim=start={start:.12f}:"
                        f"duration={duration:.12f},asetpts=PTS-STARTPTS[a{index}]"
                    )
                    output_options.extend(["-map", f"[a{index}]", "-c:a", "aac", "-b:a", "320k"])
                output_options.extend([
                    "-r", rate_text, "-fps_mode", "cfr", "-c:v", "libx264",
                    "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p",
                    "-threads:v", "2", "-movflags", "+faststart", temporary_path,
                ])
            completed = subprocess.run(
                [*command, "-filter_complex", ";".join(filters), *output_options],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=1200,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if completed.returncode != 0:
                detail = (completed.stderr or "").strip()[-600:]
                raise RuntimeError(
                    "FFmpeg could not extract the seamless H3 shot assets"
                    + (f": {detail}" if detail else ".")
                )
        for temporary_path, _output_path, _filename, span in pending:
            if not os.path.isfile(temporary_path) or os.path.getsize(temporary_path) <= 0:
                raise RuntimeError(
                    f"FFmpeg did not write H3 shot {span['clip_index'] + 1}."
                )
            extracted_timeline = _director_probe_video_timeline(
                temporary_path, ffprobe,
            )
            if (
                not extracted_timeline
                or extracted_timeline["frame_count"] != span["frame_count"]
                or not math.isclose(
                    extracted_timeline["fps"], expected_fps,
                    rel_tol=1e-6, abs_tol=1e-3,
                )
                or (source_timeline["has_audio"] and not extracted_timeline["has_audio"])
            ):
                raise RuntimeError(
                    f"FFprobe could not verify the media for H3 shot {span['clip_index'] + 1}."
                )

        for temporary_path, output_path, filename, span in pending:
            os.replace(temporary_path, output_path)
            installed.append(output_path)
            sidecar = os.path.splitext(output_path)[0] + ".meta.json"
            installed.append(sidecar)
            with _pipeline_file_lock:
                _write_pipeline_json_unlocked(
                    sidecar,
                    {
                        "params": {"_director_pipeline_id": pid},
                        "director_pipeline_id": pid,
                        "director_artifact_kind": "clip",
                        "director_clip_index": span["clip_index"],
                        "director_source_filename": source_basename,
                        "director_source_start_frame": span["start_frame"],
                        "director_source_end_frame": span["end_frame"],
                        "director_source_fps": expected_fps,
                        "director_clip_frame_count": span["frame_count"],
                        "generation_mode": "video",
                        "created_at": time.time(),
                        "output_filename": filename,
                    },
                )
            span["source_filename"] = source_basename
            span["frame_rate"] = rate_text

        return [item[2] for item in pending], spans
    except Exception:
        for path in installed:
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        raise
    finally:
        staging.cleanup()


def _clip_video_slots(
    output_files: list[str], clip_count: int,
) -> list[Optional[str]]:
    """Preserve explicit sparse clip indices, with legacy prefix fallback."""
    indexed = getattr(output_files, "clip_output_files", None)
    if isinstance(indexed, dict) and indexed and clip_count > 0:
        slots: list[Optional[str]] = [None] * clip_count
        for index, filename in indexed.items():
            try:
                position = int(index)
            except (TypeError, ValueError):
                continue
            if 0 <= position < clip_count and filename:
                slots[position] = filename
        if any(slots):
            return slots
    return _map_completed_clip_videos(output_files, clip_count)


def _save_pipeline_state(pid: str) -> bool:
    """Serialize one live pipeline snapshot without racing other writers."""
    with _pipeline_file_lock:
        return _save_pipeline_state_locked(pid)


def _save_pipeline_state_locked(pid: str) -> bool:
    """Serialize pipeline state to JSON on disk. Called at phase boundaries."""
    with _pipeline_lock:
        p = _pipelines.get(pid)
        if not p:
            return False
        p = dict(p)  # shallow copy for safe access outside lock

    out_dir = p.get("out_dir") or (_wgp.save_path if _wgp else "outputs")
    params = p.get("params", {})

    # Build per-clip state
    from services.director.reference_inputs import director_shot_cast_options

    clip_plans = p.get("clip_plans", [])
    clip_images = p.get("clip_images", [])
    pre_polish = p.get("_clip_plans_pre_polish", [])
    clip_timings = p.get("_clip_timings", {})

    # Per-clip video filenames. Multi-clip output files are emitted in clip
    # order, followed by the optional *_multiclip join. Preserve a completed
    # prefix after cancellation so the Dashboard can rerun/rejoin those clips.
    clip_videos = p.get("_clip_video_files") or []
    clip_video_source_spans = p.get("_clip_video_source_spans") or []
    clip_takes = p.get("_clip_takes") or []
    selected_take_ids = p.get("_clip_selected_take_ids") or {}
    approved_take_filenames = p.get("_clip_approved_take_filenames") or []
    approved_take_fingerprints = p.get("_clip_approved_take_fingerprints") or []
    if not clip_videos and not params.get("seamless", True):
        clip_videos = _clip_video_slots(
            p.get("output_files") or [], len(clip_plans),
        )

    clips = []
    for i, plan in enumerate(clip_plans):
        clip_state = {
            "index": i,
            "planned_clip": p.get("_planned_clips", [{}] * (i + 1))[i] if i < len(p.get("_planned_clips", [])) else None,
            "image_prompt": plan.get("image_prompt", ""),
            "video_prompt": plan.get("video_prompt", ""),
            "visual_changes": plan.get("visual_changes", []) or [],
            "image_source": plan.get("image_source", "original"),
            "keyframe_prompts": plan.get("keyframe_prompts", []) or [],
            "window_prompts": plan.get("window_prompts", []) or [],
            "window_count": plan.get("window_count", 1),
            "_director_dialogue_beats": (
                plan.get("_director_dialogue_beats", []) or []
            ),
            "_director_subjects_on_screen": (
                plan.get("_director_subjects_on_screen", []) or []
            ),
            "_director_duration_sec": plan.get("_director_duration_sec"),
            "_director_authored_duration_sec": plan.get(
                "_director_authored_duration_sec"
            ),
            "_director_prompt_user_edited": bool(
                plan.get("_director_prompt_user_edited")
            ),
            "_director_vocal_contract": plan.get("_director_vocal_contract"),
            "_director_h3_source_prompt": plan.get("_director_h3_source_prompt"),
            "_director_h3_compiled_prompt": plan.get("_director_h3_compiled_prompt"),
            "_director_h3_prompt_mode": plan.get("_director_h3_prompt_mode"),
            "_director_h3_model_family": plan.get("_director_h3_model_family"),
            "_director_speaker_registry": plan.get("_director_speaker_registry"),
            "_director_project_context": plan.get("_director_project_context"),
            "_director_environment": plan.get("_director_environment"),
            "_director_visual_style": plan.get("_director_visual_style"),
            "_director_opening_blocking": plan.get("_director_opening_blocking"),
            "_director_closing_blocking": plan.get("_director_closing_blocking"),
            "_director_audio_plan": plan.get("_director_audio_plan"),
            "_director_audio_policy": plan.get("_director_audio_policy"),
            "_director_dialogue_manifest_authoritative": plan.get("_director_dialogue_manifest_authoritative"),
            "_director_source_contract": plan.get("_director_source_contract"),
            "_director_music_narrative": plan.get("_director_music_narrative"),
            "_director_music_arc": plan.get("_director_music_arc"),
            "_director_source_event_ids": plan.get("_director_source_event_ids"),
            "_director_physical_state": plan.get("_director_physical_state"),
            "image_prompt_pre_polish": pre_polish[i].get("image_prompt", "") if i < len(pre_polish) else None,
            "video_prompt_pre_polish": pre_polish[i].get("video_prompt", "") if i < len(pre_polish) else None,
            # Per-window and per-keyframe pre-polish snapshots so the
            # Dashboard can show before/after diffs for windowed shots
            # (≥21s) and for keyframe prompts. Without these, windowed
            # shots showed no polish diff because video_prompt is
            # skipped by Pass 3 when window_prompts exist (its content
            # is unused at generation time anyway).
            "window_prompts_pre_polish": pre_polish[i].get("window_prompts", []) if i < len(pre_polish) else None,
            "keyframe_prompts_pre_polish": pre_polish[i].get("keyframe_prompts", []) if i < len(pre_polish) else None,
            "start_image_filename": clip_images[i] if i < len(clip_images) else None,
            "start_from_previous": bool(plan.get("start_from_previous")),
            "end_on_next": bool(plan.get("end_on_next")),
            "start_anchor_filename": plan.get("start_anchor_filename"),
            "end_anchor_filename": plan.get("end_anchor_filename"),
            "_director_boundary_anchor_sources": copy.deepcopy(
                plan.get("_director_boundary_anchor_sources") or []
            ),
            "keyframe_filenames": (p.get("_clip_keyframes", []) or [])[i] if i < len(p.get("_clip_keyframes", [])) else [],
            "video_filename": clip_videos[i] if i < len(clip_videos) else None,
            "video_source_span": (
                copy.deepcopy(clip_video_source_spans[i])
                if i < len(clip_video_source_spans)
                and isinstance(clip_video_source_spans[i], dict)
                else None
            ),
            "takes": copy.deepcopy(
                clip_takes[i] if i < len(clip_takes) and isinstance(clip_takes[i], list) else []
            ),
            "selected_take_id": selected_take_ids.get(str(i)),
            "approved_take_filename": (
                approved_take_filenames[i]
                if i < len(approved_take_filenames) else None
            ),
            "approved_take_fingerprint": (
                approved_take_fingerprints[i]
                if i < len(approved_take_fingerprints) else None
            ),
            "video_stale": bool(plan.get("video_stale")),
            "shot_reference_cast": plan.get("shot_reference_cast"),
            "tag": (p.get("_clip_tags", []) or [])[i] if i < len(p.get("_clip_tags", [])) else None,
            "image_gen_time_sec": clip_timings.get(f"image_{i}"),
            "video_gen_time_sec": clip_timings.get(f"video_{i}"),
        }
        clips.append(clip_state)

    state = {
        "version": PIPELINE_STATE_VERSION,
        "pipeline_id": pid,
        # A project may have many immutable render revisions.  The first run
        # owns project_id; Open & Edit carries it forward and records the
        # source run as parent_pipeline_id.
        "project_id": params.get("_director_project_id") or pid,
        "parent_pipeline_id": params.get("_director_parent_pipeline_id"),
        "render_stage": p.get("render_stage") or params.get("_director_render_stage"),
        "draft_final": copy.deepcopy(p.get("draft_final")) if p.get("draft_final") else None,
        "queue_entry_id": params.get("_director_queue_entry_id"),
        "created_at": p.get("created_at"),
        "completed_at": p.get("_completed_at"),
        "status": p.get("status", "unknown"),
        # Persist the user-visible terminal reason and the last meaningful
        # progress snapshot. Without these, a browser/server reconnect turns
        # a precise 48/48 planning failure into an unexplained generic card.
        "phase": p.get("phase"),
        "progress": copy.deepcopy(p.get("progress") or {}),
        "error": p.get("error"),
        "workspace": p.get("workspace") or "default",
        "pipeline_type": params.get("pipeline_type", "music_video"),
        "scene_description": params.get("scene_description", ""),
        "reference_image_path": params.get("reference_image_path"),
        # A no-reference run creates its own visual anchor inside the output
        # directory.  Keep the basename separate from the user's input path so
        # reruns and resume can reuse it without pretending the user uploaded
        # a reference image.
        "generated_reference_image_filename": (
            params.get("generated_reference_image_filename")
            or p.get("generated_reference_image_filename")
        ),
        "character_ref_paths": params.get("character_ref_paths", []),
        "location_ref_paths": params.get("location_ref_paths", []),
        "shot_cast_options": director_shot_cast_options(params),
        "auto_mode": params.get("auto_mode", True),
        "seamless": params.get("seamless", True),
        "image_model": params.get("image_model", ""),
        "video_model": params.get("video_model", ""),
        "shot_image_policy": _director_effective_shot_image_policy(params),
        "shot_image_guidance": params.get("shot_image_guidance", "auto"),
        "image_loras": params.get("image_loras", {}),
        "video_loras": params.get("video_loras", {}),
        "image_params": params.get("image_params", {}),
        "video_params": params.get("video_params", {}),
        "director_resolution_preset": params.get("director_resolution_preset"),
        "director_aspect_ratio": params.get("director_aspect_ratio"),
        "video_execution_profile": params.get(
            "_director_video_execution_profile", {}
        ),
        # UI state is intentionally distinct from the immutable execution
        # request.  It contains Director-only controls and presentation state
        # that are not needed by the renderer but are required to reopen the
        # project faithfully in the chat/editor.
        "director_ui_snapshot": params.get("director_ui_snapshot", {}),
        "asset_manifest": params.get("_director_asset_manifest", {}),
        "title_cards": copy.deepcopy(params.get("title_cards") or []),
        "title_card_artifacts": copy.deepcopy(
            p.get("_director_title_card_artifacts") or []
        ),
        "llm_log": p.get("_llm_log"),
        "llm_drafts": copy.deepcopy(p.get("_llm_drafts") or []),
        # Long-form planners publish completed outline/sequence batches as
        # they go.  Keeping this separate from final clip_plans lets a failed
        # or interrupted planning run resume at the first unfinished unit
        # instead of repeating ten or more minutes of successful LLM work.
        "planning_checkpoint": p.get("_planning_checkpoint") or None,
        "clips": clips,
        "output_files": p.get("output_files", []),
        "total_time_sec": (time.time() - p["created_at"]) if p.get("created_at") else None,
        # Full original request params, verbatim (it's the JSON dict the
        # endpoint received, so it's serializable). This is what makes a
        # crashed pipeline faithfully resumable — music-video mode in
        # particular depends on the analyzed audio track, character list, and
        # per-clip frame counts that the flattened per-clip state above does
        # not carry. resume_pipeline() rehydrates from here.
        "_params_snapshot": params,
    }

    try:
        os.makedirs(out_dir, exist_ok=True)
        filepath = os.path.join(out_dir, f"{_PIPELINE_FILE_PREFIX}{pid}.json")
        _write_pipeline_json_unlocked(filepath, state)
        return True
    except Exception as e:
        print(f"[Pipeline] Failed to save state for {pid}: {e}")
        return False


def _normalize_interrupted_repair(state: dict, pid: str) -> bool:
    """Mark a persisted active repair interrupted when its worker is gone.

    Browser reloads leave the non-daemon worker registered, so they continue
    normally.  A Maestro process restart removes the registry; changing the
    saved status makes that distinction visible and leaves Repair available as
    an idempotent resume-from-disk operation.
    """
    repair = state.get("repair")
    if not isinstance(repair, dict):
        return False
    if repair.get("status") not in _REPAIR_ACTIVE_STATUSES:
        return False
    operation_id = repair.get("operation_id")
    with _pipeline_lock:
        control = _pipeline_repairs.get(pid)
        worker_present = bool(
            control
            and control.get("operation_id") == operation_id
        )
    if worker_present:
        return False

    now = time.time()
    repair.update({
        "status": "interrupted",
        "phase": "interrupted",
        "clip_index": None,
        "message": "Repair was interrupted when Maestro stopped. Start Repair again to continue.",
        "error": "Maestro stopped before the repair finished.",
        "updated_at": now,
        "completed_at": now,
    })
    return True


def _pipeline_search_dirs(out_dir: str) -> list[tuple[str, str]]:
    """``(workspace, folder)`` pairs that can hold saved pipeline states.

    The output root first, then every immediate sub-folder (as before nested
    workspaces existed), then nested workspace folders at any depth.
    """
    from services.workspace_paths import iter_workspace_dirs

    if not os.path.isdir(out_dir):
        return []
    pairs = [("default", out_dir)]
    seen = {os.path.normcase(os.path.abspath(out_dir))}
    candidates = []
    try:
        names = os.listdir(out_dir)
    except OSError:
        names = []
    for name in names:
        candidates.append((name, os.path.join(out_dir, name)))
    candidates.extend(iter_workspace_dirs(out_dir)[1:])
    for workspace, directory in candidates:
        key = os.path.normcase(os.path.abspath(directory))
        if key in seen or not os.path.isdir(directory):
            continue
        seen.add(key)
        pairs.append((workspace, directory))
    return pairs


def rebase_live_workspace_state(base_out_dir: str, rebase) -> None:
    """Point in-memory pipelines and the persistent queue at a moved folder.

    ``rebase`` is a :class:`services.workspace_relocation.WorkspaceRebase`.
    Saved pipeline JSON inside the moved folder is rewritten separately; this
    covers what Maestro holds in memory and would otherwise write back.
    """
    with _pipeline_lock:
        for pipeline in _pipelines.values():
            if isinstance(pipeline, dict):
                rebase.rebase_in_place(pipeline)
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        if rebase.rebase_in_place(state):
            _write_director_queue_locked(base_out_dir, state)


def list_pipeline_states(out_dir: str) -> list[dict]:
    """Scan directory for saved pipeline state files. Returns summary list."""
    results = []
    if not os.path.isdir(out_dir):
        return results
    # Scan the output root and every workspace folder (nested ones too)
    for scan_workspace, scan_dir in _pipeline_search_dirs(out_dir):
        for fname in os.listdir(scan_dir):
            if fname.startswith(_PIPELINE_FILE_PREFIX) and fname.endswith(".json"):
                try:
                    filepath = os.path.join(scan_dir, fname)
                    with _pipeline_file_lock:
                        with open(filepath, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        repaired_data = repair_payload(data)
                        text_changed = repaired_data != data
                        data = repaired_data
                        # Normalize and replace the exact snapshot read while
                        # retaining the file lock. Releasing it between read
                        # and write let a repair worker publish newer progress
                        # that this stale list snapshot then overwrote.
                        pid = data.get("pipeline_id", "")
                        changed = _normalize_interrupted_repair(data, pid) or text_changed

                        # Detect stale "running" pipelines while retaining the
                        # same serialization boundary as repair normalization.
                        status = data.get("status", "unknown")
                        with _pipeline_lock:
                            pipeline_present = pid in _pipelines
                        if status == "running" and not pipeline_present:
                            data["status"] = "crashed"
                            status = "crashed"
                            changed = True
                        if changed:
                            _write_pipeline_json_unlocked(filepath, data)
                    results.append({
                        "id": pid,
                        "status": status,
                        "pipeline_type": data.get("pipeline_type", ""),
                        "created_at": data.get("created_at"),
                        "clip_count": len(data.get("clips", [])),
                        "output_count": len(data.get("output_files", [])),
                        "scene_description": (data.get("scene_description", "") or "")[:100],
                        "workspace": scan_workspace,
                        "parent_pipeline_id": data.get("parent_pipeline_id"),
                        "render_stage": data.get("render_stage"),
                        "draft_final": copy.deepcopy(data.get("draft_final")),
                        "repair_status": (data.get("repair") or {}).get("status"),
                        "_filepath": filepath,
                    })
                except Exception:
                    pass
    results.sort(key=lambda x: x.get("created_at") or 0, reverse=True)
    return results


def build_pipeline_first_frame_thumbnail(
    out_dir: str,
    pid: str,
    *,
    ffmpeg: str = "ffmpeg",
) -> Optional[str]:
    """Return a cached first-frame thumbnail for a saved Director film."""
    filepath = _find_pipeline_file(out_dir, pid)
    if not filepath:
        return None
    pipeline_dir = os.path.dirname(filepath)
    try:
        with _pipeline_file_lock:
            with open(filepath, "r", encoding="utf-8") as handle:
                state = _backfill_clip_video_filenames(json.load(handle), pipeline_dir)
    except (OSError, ValueError):
        return None

    candidates = [
        clip.get("video_filename")
        for clip in (state.get("clips") or [])
        if isinstance(clip, dict) and clip.get("video_filename")
    ]
    candidates.extend(state.get("output_files") or [])
    root = os.path.realpath(os.path.abspath(pipeline_dir))
    source_path = None
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        extension = os.path.splitext(candidate)[1].lower()
        if extension not in {".mp4", ".mov", ".mkv", ".webm"}:
            continue
        path = candidate if os.path.isabs(candidate) else os.path.join(root, candidate)
        resolved = os.path.realpath(os.path.abspath(path))
        try:
            if os.path.commonpath([root, resolved]) != root:
                continue
        except ValueError:
            continue
        if os.path.isfile(resolved):
            source_path = resolved
            break
    if not source_path:
        return None

    cache_dir = os.path.join(pipeline_dir, ".maestro-editor", "director-thumbnails")
    thumbnail_path = os.path.join(cache_dir, f"{pid}.jpg")
    try:
        if (
            os.path.isfile(thumbnail_path)
            and os.path.getmtime(thumbnail_path) >= os.path.getmtime(source_path)
        ):
            return thumbnail_path
        os.makedirs(cache_dir, exist_ok=True)
        temporary = os.path.join(cache_dir, f"{pid}.{uuid.uuid4().hex[:8]}.part.jpg")
        completed = subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", "0", "-i", source_path, "-frames:v", "1",
                "-vf", "scale=640:360:force_original_aspect_ratio=decrease,"
                "pad=640:360:(ow-iw)/2:(oh-ih)/2:color=black",
                "-q:v", "3", temporary,
            ],
            capture_output=True,
            timeout=90,
        )
        if completed.returncode == 0 and os.path.isfile(temporary):
            os.replace(temporary, thumbnail_path)
        elif os.path.isfile(temporary):
            os.remove(temporary)
    except (OSError, subprocess.SubprocessError):
        return None
    return thumbnail_path if os.path.isfile(thumbnail_path) else None


def _director_valid_saved_video_source_span(value) -> bool:
    if not isinstance(value, dict):
        return False
    source = value.get("source_filename")
    start = value.get("start_frame")
    end = value.get("end_frame")
    count = value.get("frame_count")
    fps = value.get("fps")
    if (
        not isinstance(source, str) or not source
        or os.path.basename(source) != source
        or isinstance(start, bool) or not isinstance(start, int) or start < 0
        or isinstance(end, bool) or not isinstance(end, int) or end <= start
        or isinstance(count, bool) or not isinstance(count, int)
        or count != end - start
        or isinstance(fps, bool) or not isinstance(fps, (int, float))
        or not math.isfinite(float(fps)) or float(fps) <= 0
    ):
        return False
    return True


def _director_sidecar_matches_video_source_span(meta: dict, span: dict) -> bool:
    if not _director_valid_saved_video_source_span(span):
        return False
    try:
        sidecar_fps = float(meta.get("director_source_fps"))
    except (TypeError, ValueError):
        return False
    return (
        meta.get("director_source_filename") == span["source_filename"]
        and meta.get("director_source_start_frame") == span["start_frame"]
        and meta.get("director_source_end_frame") == span["end_frame"]
        and meta.get("director_clip_frame_count") == span["frame_count"]
        and math.isclose(sidecar_fps, float(span["fps"]), rel_tol=1e-9, abs_tol=1e-9)
    )


def _backfill_clip_video_filenames(state: dict, state_dir: str) -> dict:
    """Recover missing clip links from the saved output list or owned sidecars."""
    clips = state.get("clips") or []
    missing = {i for i, clip in enumerate(clips) if not clip.get("video_filename")}
    if not missing:
        return state

    outputs = state.get("output_files") or []
    # Older states listed their clips in order with an optional joined master.
    # Use that ordering only when every slot is accounted for and the existing
    # links agree. A partial list cannot safely identify sparse clip indices.
    ordered = _map_completed_clip_videos(outputs, len(clips))
    if (
        state.get("seamless") is not True
        and all(ordered)
        and len(ordered) == len(clips)
        and len(set(ordered)) == len(clips)
    ):
        if all(not clip.get("video_filename") or clip["video_filename"] == ordered[i]
               for i, clip in enumerate(clips)):
            invalid = _invalid_saved_media_numbers(ordered, len(clips), state_dir, "video")
            for i in missing.difference(number - 1 for number in invalid):
                clips[i]["video_filename"] = ordered[i]
            missing = {i for i in missing if not clips[i].get("video_filename")}

    pid = state.get("pipeline_id")
    if (
        not missing or not pid
        or state.get("status") in _ACTIVE_PIPELINE_STATUSES
    ):
        return state
    try:
        entries = os.listdir(state_dir)
    except OSError:
        return state

    # Sidecars record the exact run and clip index. A different revision or
    # several unselected takes for a slot do not establish ownership.
    linked = {clip.get("video_filename") for clip in clips}
    candidates: dict[int, set[str]] = {}
    for entry in entries:
        if not entry.endswith(".meta.json"):
            continue
        try:
            with open(os.path.join(state_dir, entry), encoding="utf-8") as handle:
                meta = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict) or meta.get("director_pipeline_id") != pid:
            continue
        if meta.get("director_artifact_kind") != "clip":
            continue
        index = meta.get("director_clip_index")
        filename = meta.get("output_filename")
        if state.get("seamless") is True:
            source_span = clips[index].get("video_source_span") if (
                type(index) is int and 0 <= index < len(clips)
            ) else None
            # Seamless states pre-dating retained H3 clip assets must not map
            # arbitrary indexed sidecars. A saved exact span identifies the
            # extracted source; a filename already in output_files identifies
            # an explicit later per-shot retake.
            if _director_valid_saved_video_source_span(source_span):
                if not _director_sidecar_matches_video_source_span(meta, source_span):
                    continue
            elif filename not in outputs:
                continue
        if (
            type(index) is not int or index not in missing or not isinstance(filename, str)
            or filename in linked or os.path.splitext(filename)[0] + ".meta.json" != entry
            or _invalid_saved_media_numbers([filename], 1, state_dir, "video")
        ):
            continue
        candidates.setdefault(index, set()).add(filename)

    recovered = list(outputs)
    for index, names in sorted(candidates.items()):
        recorded = names.intersection(outputs)
        choices = recorded or names
        if len(choices) != 1:
            continue
        filename = next(iter(choices))
        clips[index]["video_filename"] = filename
        if filename not in recovered:
            recovered.append(filename)
    if recovered != outputs:
        state["output_files"] = recovered
    return state


_SAVED_MEDIA_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".webp"},
    "video": {".mkv", ".mov", ".mp4", ".webm"},
}


def _invalid_saved_media_numbers(
    filenames: list,
    expected_count: int,
    output_dir: str,
    media_kind: str,
) -> list[int]:
    """Return 1-based slots without a non-empty direct-child media file."""
    allowed_extensions = _SAVED_MEDIA_EXTENSIONS.get(media_kind)
    if allowed_extensions is None:
        raise ValueError(f"Unsupported saved media kind: {media_kind}")
    output_root = os.path.realpath(os.path.abspath(output_dir))
    normalized_root = os.path.normcase(output_root)
    invalid = []
    for index in range(expected_count):
        filename = filenames[index] if index < len(filenames) else ""
        if (
            not isinstance(filename, str)
            or not filename
            or os.path.basename(filename) != filename
        ):
            invalid.append(index + 1)
            continue
        candidate = os.path.realpath(os.path.join(output_root, filename))
        if (
            os.path.normcase(os.path.dirname(candidate)) != normalized_root
            or os.path.splitext(filename)[1].lower() not in allowed_extensions
            or not os.path.isfile(candidate)
        ):
            invalid.append(index + 1)
            continue
        try:
            if os.path.getsize(candidate) <= 0:
                invalid.append(index + 1)
        except OSError:
            invalid.append(index + 1)
    return invalid


def _require_video_start_images(
    clip_images: list,
    clip_count: int,
    output_dir: str,
) -> None:
    """Stop the video phase rather than silently falling back to T2V."""
    invalid = _invalid_saved_media_numbers(
        clip_images, clip_count, output_dir, "image",
    )
    if not invalid:
        return
    invalid_labels = ", ".join(str(index) for index in invalid)
    raise RuntimeError(
        "Start-image generation did not produce valid recorded files for "
        f"shot(s) {invalid_labels}; video generation was not started. "
        "Use the Dashboard to regenerate the missing images."
    )


def _uses_recorded_shot_images(params: dict, policy: str) -> bool:
    """None skips image generation, not explicitly reviewed scene images.

    Do not infer this from leftover ``clip_images``: changing a generated
    project to prompt-only must not reuse stale generated composition.
    Prepared paths are the explicit per-scene upload/review contract and are
    retained in the saved params snapshot for reruns and resume.
    """
    prepared = params.get("prepared_clip_image_paths")
    return shot_images_required(policy) or (
        isinstance(prepared, list) and bool(prepared)
    )


def _prepare_reviewed_shot_images(paths: list, count: int, out_dir: str) -> list[str]:
    """Record reviewed starts as direct-child files owned by this pipeline.

    Input materialization may place these files in a nested asset directory,
    or legacy callers may submit absolute files from another workspace. Copy
    them into the same bounded layout as generated starts so persistence and
    rerun validation keep their existing path-containment checks.
    """
    if len(paths) != count:
        raise ValueError("Reviewed scene images must contain one image per shot.")
    sources = []
    for index, value in enumerate(paths):
        if (
            not isinstance(value, str)
            or not value
            or os.path.splitext(value)[1].lower() not in _SAVED_MEDIA_EXTENSIONS["image"]
            or not os.path.isfile(value)
            or os.path.getsize(value) <= 0
        ):
            raise ValueError(
                f"Reviewed start image for shot {index + 1} is missing or invalid. "
                "Upload its image again before generating video."
            )
        sources.append(os.path.realpath(value))
    root = os.path.realpath(out_dir)
    os.makedirs(root, exist_ok=True)
    copied = {}
    recorded = []
    for index, source in enumerate(sources):
        if os.path.normcase(os.path.dirname(source)) == os.path.normcase(root):
            target = source
        elif source in copied:
            target = copied[source]
        else:
            extension = os.path.splitext(source)[1].lower()
            target = os.path.join(root, f"manual_shot_{index + 1}_{uuid.uuid4().hex[:12]}{extension}")
            try:
                shutil.copy2(source, target)
            except Exception:
                if os.path.isfile(target):
                    os.remove(target)
                raise
            copied[source] = target
        recorded.append(os.path.basename(target))
    return recorded


def _repair_saved_h3_frame_lattice(state: dict) -> bool:
    """Upgrade legacy Director clip timing to H3's native frame lattice.

    Older projects and generic media-duration fallbacks can contain ordinary
    24-fps counts such as 120 frames for five seconds. H3 requires 124 frames
    followed by 17-frame increments. Repair the complete saved timeline as a
    unit, mark any already-rendered affected clips stale, and let Dashboard
    repair regenerate them instead of failing before a job can be queued.
    """

    if not isinstance(state, dict):
        return False
    snapshot = state.get("_params_snapshot")
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    video_model = str(
        state.get("video_model") or snapshot.get("video_model") or ""
    )
    model_def = {}
    try:
        getter = getattr(_wgp, "get_model_def", None)
        if callable(getter):
            model_def = getter(video_model) or {}
    except Exception:
        model_def = {}
    architecture = str(model_def.get("architecture") or video_model).lower()
    if not architecture.startswith("minimax_h3"):
        return False

    try:
        fps = float(model_def.get("fps") or snapshot.get("fps") or 24)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("invalid fps")
    except (TypeError, ValueError):
        fps = 24.0
    minimum = int(model_def.get("frames_minimum") or 124)
    maximum = int(model_def.get("frames_maximum") or 345)
    frame_step = int(model_def.get("frames_steps") or 17)
    clips = state.get("clips") or []
    if not isinstance(clips, list) or not clips:
        return False

    from models.minimax_h3.minimax_h3_handler import (
        normalize_h3_clip_frame_schedule,
    )

    requested: list[int] = []
    metadata_missing: list[bool] = []
    for clip in clips:
        planned = clip.get("planned_clip") if isinstance(clip, dict) else None
        planned = planned if isinstance(planned, dict) else {}
        raw_frames = planned.get("duration_frames")
        missing = raw_frames in (None, "", 0, "0")
        try:
            frame_count = int(round(float(raw_frames)))
        except (TypeError, ValueError, OverflowError):
            frame_count = 0
        if frame_count <= 0:
            try:
                duration = float(planned.get("duration_sec") or 0)
            except (TypeError, ValueError):
                duration = 0.0
            if duration <= 0:
                try:
                    duration = float(planned.get("end") or 0) - float(
                        planned.get("start") or 0
                    )
                except (TypeError, ValueError):
                    duration = 0.0
            if duration <= 0 and isinstance(clip, dict):
                try:
                    duration = float(clip.get("_director_duration_sec") or 0)
                except (TypeError, ValueError):
                    duration = 0.0
            frame_count = round(max(0.0, duration) * fps)
        requested.append(frame_count)
        metadata_missing.append(missing)

    # A legacy long section needs subdivision with its prompts/images, not
    # a one-for-one clamp while merely opening the Dashboard.
    if any(frames > maximum for frames in requested):
        return False
    repaired = normalize_h3_clip_frame_schedule(
        requested,
        minimum_frames=minimum,
        maximum_frames=maximum,
        frame_step=frame_step,
    )
    changed_indices = [
        index
        for index, (before, after, missing) in enumerate(
            zip(requested, repaired, metadata_missing)
        )
        if missing or before != after
    ]
    if not changed_indices:
        return False
    # Retiming one clip shifts the source-media start time of every clip that
    # follows it. Regenerate that entire suffix so old audio/video slices are
    # never reused against the repaired timeline.
    stale_indices = set(range(min(changed_indices), len(clips)))

    first_plan = clips[0].get("planned_clip") or {}
    try:
        cursor = float(first_plan.get("start") or 0.0)
    except (TypeError, ValueError):
        cursor = 0.0
    snapshot_plans = snapshot.get("planned_clips")
    if not isinstance(snapshot_plans, list):
        snapshot_plans = []

    for index, (clip, frame_count) in enumerate(zip(clips, repaired)):
        if not isinstance(clip, dict):
            continue
        planned = clip.get("planned_clip")
        if not isinstance(planned, dict):
            planned = {}
            clip["planned_clip"] = planned
        duration = frame_count / fps
        planned.update({
            "start": cursor,
            "end": cursor + duration,
            "duration_sec": duration,
            "duration_frames": frame_count,
        })
        clip["_director_duration_sec"] = duration
        if index in stale_indices:
            clip["video_stale"] = True
        if index < len(snapshot_plans) and isinstance(snapshot_plans[index], dict):
            snapshot_plans[index].update(planned)
        cursor += duration

    if snapshot:
        snapshot["planned_clips"] = snapshot_plans
    state["_h3_frame_lattice_repair"] = {
        "version": 1,
        "clip_indices": [index + 1 for index in changed_indices],
        "stale_clip_indices": [index + 1 for index in sorted(stale_indices)],
        "original_frames": requested,
        "repaired_frames": repaired,
    }
    print(
        f"[Director {state.get('id') or 'saved'}] Repaired legacy H3 clip "
        f"frame schedule: {requested} -> {repaired}."
    )
    return True


def load_pipeline_state(out_dir: str, pid: str) -> Optional[dict]:
    """Load a saved state while serialized against deletion/replacement."""
    with _pipeline_file_lock:
        state = _load_pipeline_state_locked(out_dir, pid)
    if state and "shot_cast_options" not in state:
        from services.director.reference_inputs import director_shot_cast_options

        state["shot_cast_options"] = director_shot_cast_options(state.get("_params_snapshot") or {})
    return state


def _load_pipeline_state_locked(out_dir: str, pid: str) -> Optional[dict]:
    """Load a saved pipeline state by ID. Searches out_dir and subdirectories."""
    filepath = _find_pipeline_file(out_dir, pid)
    if not filepath:
        return None
    with open(filepath, encoding="utf-8") as handle:
        loaded_state = json.load(handle)
    state = repair_payload(loaded_state)
    _normalize_interrupted_repair(state, pid)
    _repair_saved_h3_frame_lattice(state)
    _backfill_clip_video_filenames(state, os.path.dirname(filepath))
    if state != loaded_state:
        _write_pipeline_json_unlocked(filepath, state)
    return state


def update_clip_tag(out_dir: str, pid: str, clip_index: int, tag: Optional[str]) -> bool:
    if not _claim_pipeline_operation(pid):
        raise PipelineBusyError("Pipeline is still active; try again shortly.")
    try:
        with _pipeline_file_lock:
            updated = _update_clip_tag_locked(out_dir, pid, clip_index, tag)
        if updated:
            state = load_pipeline_state(out_dir, pid) or {}
            _sync_live_pipeline_clip_state(pid, state)
        return updated
    finally:
        _release_pipeline_operation(pid)


def update_clip_prompt(out_dir: str, pid: str, clip_index: int, update: dict) -> bool:
    """Persist reviewed prompt text without starting image or video generation."""
    if not _claim_pipeline_operation(pid):
        raise PipelineBusyError("Pipeline is still active; try again shortly.")
    try:
        if not isinstance(update, dict):
            raise ValueError("Prompt update must be a JSON object")
        supplied = {key: update[key] for key in (
            "image_prompt", "video_prompt", "window_prompts", "shot_reference_cast",
        ) if key in update}
        if not supplied:
            raise ValueError("No prompt field was supplied")
        for key in ("image_prompt", "video_prompt"):
            if key in supplied and not isinstance(supplied[key], str):
                raise ValueError(f"{key} must be text")
        if "window_prompts" in supplied and (
            not isinstance(supplied["window_prompts"], list)
            or not supplied["window_prompts"]
            or not all(isinstance(item, str) for item in supplied["window_prompts"])
        ):
            raise ValueError("window_prompts must be a non-empty list of text prompts")

        if "shot_reference_cast" in supplied:
            cast = supplied["shot_reference_cast"]
            if cast is not None and (
                not isinstance(cast, list) or not all(isinstance(item, str) for item in cast)
            ):
                raise ValueError("Shot cast must be Auto or a list of character references")

        def apply_update(state):
            clips = state.get("clips", [])
            if clip_index < 0 or clip_index >= len(clips):
                raise ValueError(f"Clip index {clip_index} out of range")
            clip = clips[clip_index]
            previous_source = _director_anchor_source_snapshot(
                clip, clip_index,
            )
            existing_windows = clip.get("window_prompts") or []
            if "video_prompt" in supplied and len(existing_windows) > 1:
                raise ValueError(
                    "This clip has multiple window prompts; save window_prompts instead"
                )
            previous_prompt = clip.get("video_prompt", "")
            if "shot_reference_cast" in supplied:
                from services.director.reference_inputs import director_shot_cast_options

                choices = {
                    option["id"] for option in director_shot_cast_options(
                        state.get("_params_snapshot") or {},
                    )
                }
                cast = supplied["shot_reference_cast"]
                if cast is not None and (not choices or not set(cast) <= choices):
                    raise ValueError("Choose cast members from this project's character references")
                if clip.get("video_filename") and clip.get("shot_reference_cast") != cast:
                    clip["video_stale"] = True
            clip.update(supplied)
            if "window_prompts" in supplied:
                clip["video_prompt"] = "\n".join(supplied["window_prompts"])
            elif "video_prompt" in supplied and len(existing_windows) == 1:
                clip["window_prompts"] = [supplied["video_prompt"]]
            if "video_prompt" in supplied or "window_prompts" in supplied:
                # Reviewed text becomes the new source of truth. Old structured
                # H3 caches would otherwise restore the pre-edit prompt during
                # rerun preflight.
                clip["_director_h3_source_prompt"] = clip["video_prompt"]
                clip["_director_prompt_user_edited"] = True
                clip["_director_h3_compiled_prompt"] = ""
                clip["_director_dialogue_beats"] = []
                if clip.get("video_filename") and clip["video_prompt"] != previous_prompt:
                    clip.setdefault("_director_rendered_prompt", previous_prompt)
                    clip["video_stale"] = True
            if clip.get("video_stale"):
                _mark_director_anchor_dependents_stale(
                    state,
                    clip_index,
                    previous_source,
                    str(clip.get("video_filename") or ""),
                    force=True,
                )

        with _pipeline_file_lock:
            updated = _update_saved_pipeline_locked(out_dir, pid, apply_update)
        if updated is not None:
            _sync_live_pipeline_clip_state(pid, updated)
        return updated is not None
    finally:
        _release_pipeline_operation(pid)


def update_clip_boundary_anchors(
    out_dir: str,
    pid: str,
    clip_index: int,
    *,
    start_from_previous: bool,
    end_on_next: bool,
) -> dict:
    """Save optional first/last-frame links to the adjacent rendered shots."""
    if not isinstance(start_from_previous, bool) or not isinstance(end_on_next, bool):
        raise ValueError("Boundary anchor choices must be true or false.")
    if not _claim_pipeline_operation(pid):
        raise PipelineBusyError("Pipeline is still active; try again shortly.")
    try:
        result = {}

        def apply_update(state):
            clips = state.get("clips") or []
            if clip_index < 0 or clip_index >= len(clips):
                raise ValueError(f"Clip index {clip_index} out of range")
            if start_from_previous and clip_index == 0:
                raise ValueError("The opening shot has no previous shot to anchor from.")
            if end_on_next and clip_index + 1 >= len(clips):
                raise ValueError("The final shot has no next shot to anchor to.")
            clip = clips[clip_index]
            changed = (
                bool(clip.get("start_from_previous")) != start_from_previous
                or bool(clip.get("end_on_next")) != end_on_next
            )
            clip["start_from_previous"] = start_from_previous
            clip["end_on_next"] = end_on_next
            if changed:
                clip.pop("_director_boundary_anchor_sources", None)
                if clip.get("video_filename"):
                    clip["video_stale"] = True
                    clip["tag"] = None
                    clip.pop("approved_take_filename", None)
                    clip.pop("approved_take_fingerprint", None)
                    _mark_director_anchor_dependents_stale(
                        state,
                        clip_index,
                        _director_anchor_source_snapshot(clip, clip_index),
                        str(clip.get("video_filename") or ""),
                        force=True,
                    )
            result.update({
                "pipeline_id": pid,
                "clip_index": clip_index,
                "start_from_previous": start_from_previous,
                "end_on_next": end_on_next,
                "video_stale": bool(clip.get("video_stale")),
            })

        with _pipeline_file_lock:
            updated = _update_saved_pipeline_locked(out_dir, pid, apply_update)
            if updated is None:
                raise ValueError(f"Pipeline {pid} not found")
        _sync_live_pipeline_clip_state(pid, updated)
        return result
    finally:
        _release_pipeline_operation(pid)


def _director_anchor_source_snapshot(source_clip: dict, clip_index: int) -> dict:
    """Identify the selected take and edit bounds used for a boundary link."""
    return {
        "clip_index": clip_index,
        "filename": source_clip.get("video_filename"),
        "selected_take_id": source_clip.get("selected_take_id"),
        "trim_start_sec": source_clip.get("trim_start_sec"),
        "trim_end_sec": source_clip.get("trim_end_sec"),
    }


def _mark_director_anchor_dependents_stale(
    state: dict,
    source_clip_index: int,
    previous_source: dict,
    new_filename: str,
    *,
    force: bool = False,
) -> None:
    """Invalidate shots whose frame boundary was rendered from a changed take."""
    clips = state.get("clips") or []
    source_clip = clips[source_clip_index] if 0 <= source_clip_index < len(clips) else {}
    if not isinstance(source_clip, dict):
        return
    new_source = _director_anchor_source_snapshot(source_clip, source_clip_index)
    new_source["filename"] = new_filename
    previous = previous_source or {}
    if not force and previous.get("filename") == new_source.get("filename") and all(
        previous.get(key) == new_source.get(key)
        for key in ("selected_take_id", "trim_start_sec", "trim_end_sec")
    ):
        return
    for dependent_index, dependent in enumerate(clips):
        if not isinstance(dependent, dict) or not dependent.get("video_filename"):
            continue
        sources = dependent.get("_director_boundary_anchor_sources") or []
        explicit_anchor = isinstance(sources, list) and any(
            isinstance(source, dict)
            and source.get("clip_index") == source_clip_index
            for source in sources
        )
        continued_segment = (
            dependent_index == source_clip_index + 1
            and _director_same_logical_scene(
                source_clip,
                source_clip.get("planned_clip") or {},
                dependent,
                dependent.get("planned_clip") or {},
            )
        )
        if explicit_anchor or continued_segment:
            dependent["video_stale"] = True
            dependent["tag"] = None
            dependent.pop("approved_take_filename", None)
            dependent.pop("approved_take_fingerprint", None)


def _update_clip_tag_locked(out_dir: str, pid: str, clip_index: int, tag: Optional[str]) -> bool:
    """Update the tag on a specific clip in a saved pipeline state."""
    state = load_pipeline_state(out_dir, pid)
    if not state:
        return False
    clips = state.get("clips", [])
    if clip_index < 0 or clip_index >= len(clips):
        return False
    clips[clip_index]["tag"] = tag

    # Bind Good approval to the exact rendered media. A later rerun or file
    # replacement must not silently carry that approval to a new take.
    if tag == "good":
        filename = clips[clip_index].get("video_filename")
        state_path = _find_pipeline_file(out_dir, pid)
        media_path = (
            os.path.join(os.path.dirname(state_path), filename)
            if state_path and isinstance(filename, str)
            and os.path.basename(filename) == filename else ""
        )
        if media_path and os.path.isfile(media_path):
            digest = hashlib.sha256()
            with open(media_path, "rb") as media:
                for block in iter(lambda: media.read(1024 * 1024), b""):
                    digest.update(block)
            clips[clip_index]["approved_take_filename"] = filename
            clips[clip_index]["approved_take_fingerprint"] = digest.hexdigest()
        else:
            clips[clip_index].pop("approved_take_filename", None)
            clips[clip_index].pop("approved_take_fingerprint", None)
    else:
        clips[clip_index].pop("approved_take_filename", None)
        clips[clip_index].pop("approved_take_fingerprint", None)

    # Find and overwrite the file
    target = f"{_PIPELINE_FILE_PREFIX}{pid}.json"
    for _workspace, search_dir in _pipeline_search_dirs(out_dir):
        filepath = os.path.join(search_dir, target)
        if os.path.isfile(filepath):
            _write_pipeline_json_unlocked(filepath, state)
            return True
    return False


def _sync_live_pipeline_clip_state(pid: str, state: dict) -> None:
    """Mirror saved clip selections and approvals into a resident snapshot."""
    clips = state.get("clips") or []
    if not clips:
        return
    with _pipeline_lock:
        live = _pipelines.get(pid)
        if live is None:
            return
        live["_clip_video_files"] = [clip.get("video_filename") for clip in clips]
        live["_clip_video_source_spans"] = [
            copy.deepcopy(clip.get("video_source_span")) for clip in clips
        ]
        live["_clip_tags"] = [clip.get("tag") for clip in clips]
        live["_clip_approved_take_filenames"] = [
            clip.get("approved_take_filename") for clip in clips
        ]
        live["_clip_approved_take_fingerprints"] = [
            clip.get("approved_take_fingerprint") for clip in clips
        ]
        plans = live.get("clip_plans") or []
        for index, clip in enumerate(clips):
            if index >= len(plans) or not isinstance(plans[index], dict):
                continue
            for key in (
                "start_from_previous", "end_on_next",
                "start_anchor_filename", "end_anchor_filename",
                "_director_boundary_anchor_sources", "video_stale",
            ):
                if key in clip:
                    plans[index][key] = copy.deepcopy(clip[key])
        live["output_files"] = list(state.get("output_files") or [])


def _find_pipeline_file(out_dir: str, pid: str) -> Optional[str]:
    """Find the JSON file path for a saved pipeline."""
    target = f"{_PIPELINE_FILE_PREFIX}{pid}.json"
    filepath = os.path.join(out_dir, target)
    if os.path.isfile(filepath):
        return filepath
    for _workspace, directory in _pipeline_search_dirs(out_dir)[1:]:
        sub = os.path.join(directory, target)
        if os.path.isfile(sub):
            return sub
    return None


def _update_saved_pipeline(out_dir: str, pid: str, updater) -> Optional[dict]:
    with _pipeline_file_lock:
        return _update_saved_pipeline_locked(out_dir, pid, updater)


def _update_saved_pipeline_locked(out_dir: str, pid: str, updater) -> Optional[dict]:
    """Load a saved pipeline, apply an updater function, save back, and return the state."""
    filepath = _find_pipeline_file(out_dir, pid)
    if not filepath:
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        state = _backfill_clip_video_filenames(
            repair_payload(json.load(f)), os.path.dirname(filepath),
        )
    updater(state)
    _write_pipeline_json_unlocked(filepath, state)
    return state


# Pipeline statuses whose run thread is (or may become) alive — a paused
# pipeline is blocked in _wait_for_resume and resurrects its state file
# on resume, so deletion must refuse these, not just "running".
_ACTIVE_PIPELINE_STATUSES = ("queued", "planning", "running", "paused")


def any_pipeline_active() -> bool:
    """True when any in-memory pipeline has a live (or resumable-in-place)
    run thread. Used by workspace deletion: between generation jobs a
    pipeline holds no _jobs entry yet will recreate its workspace folder
    on its next step."""
    with _pipeline_lock:
        return bool(
            _pipeline_threads
            or _pipeline_child_jobs
            or _pipeline_starting
            or _pipeline_operations
            or _pipeline_deleting
        ) or any(
            p.get("status") in _ACTIVE_PIPELINE_STATUSES
            for p in _pipelines.values()
        )


def delete_pipeline(out_dir: str, pid: str) -> dict:
    """Serialize deletion against every pipeline-state reader and writer."""
    if not _claim_pipeline_delete(pid):
        return {"ok": False, "error": "running"}
    try:
        with _pipeline_file_lock:
            return _delete_pipeline_locked(out_dir, pid)
    finally:
        _release_pipeline_delete(pid)


def _delete_pipeline_locked(out_dir: str, pid: str) -> dict:
    """Delete a saved pipeline and every media file it produced.

    Refuses while the pipeline is running OR paused in memory: its state
    file is re-written at phase boundaries (and on resume) and would
    resurrect mid-delete, and popping a paused pipeline's entry crashes
    its blocked run thread. The media set is the union of filenames the
    state JSON references (start images, keyframes, clip videos,
    joins/rejoins) and any media in the same folder whose .meta.json
    sidecar carries this pipeline's id stamp — the second set catches
    superseded rerun files the JSON no longer points at. Shared inputs
    in uploads/ (the song, character and location refs) are absolute
    paths outside the pipeline folder and are never touched.
    """
    with _pipeline_lock:
        mem = _pipelines.get(pid)
        if (
            pid in _pipeline_threads
            or bool(_pipeline_child_jobs.get(pid))
            or pid in _pipeline_starting
            or pid in _pipeline_operations
            or (
                mem and mem.get("status") in _ACTIVE_PIPELINE_STATUSES
            )
        ):
            return {"ok": False, "error": "running"}
    filepath = _find_pipeline_file(out_dir, pid)
    if not filepath:
        return {"ok": False, "error": "not_found"}
    pipeline_dir = os.path.dirname(filepath)

    state = None
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            state = _backfill_clip_video_filenames(json.load(f), pipeline_dir)
    except Exception:
        pass

    names = set()
    if state:
        shared_source_files = set(
            (state.get("draft_final") or {}).get("shared_source_files") or []
        )
        for clip in state.get("clips", []) or []:
            if clip.get("start_image_filename") and clip["start_image_filename"] not in shared_source_files:
                names.add(clip["start_image_filename"])
            for anchor_name in (
                clip.get("start_anchor_filename"),
                clip.get("end_anchor_filename"),
            ):
                if anchor_name and anchor_name not in shared_source_files:
                    names.add(anchor_name)
            for kf in clip.get("keyframe_filenames") or []:
                if kf and kf not in shared_source_files:
                    names.add(kf)
            if clip.get("video_filename") and clip["video_filename"] not in shared_source_files:
                names.add(clip["video_filename"])
        for out in state.get("output_files", []) or []:
            if out:
                names.add(out)
    try:
        dir_entries = os.listdir(pipeline_dir)
    except OSError:
        dir_entries = []
    # Sidecar names strip the media extension ("clip_0.mp4" ->
    # "clip_0.meta.json"), so map extensionless base -> real media file
    # before sweeping; adding the bare base would silently no-op.
    base_to_media = {}
    ambiguous_media_bases = set()
    for entry in dir_entries:
        if entry.endswith(".meta.json") or entry.startswith(_PIPELINE_FILE_PREFIX):
            continue
        stem, extension = os.path.splitext(entry)
        if extension.lower() not in GENERATED_MEDIA_EXTENSIONS:
            continue
        existing = base_to_media.setdefault(stem, entry)
        if existing != entry:
            ambiguous_media_bases.add(stem)
    for fname in dir_entries:
        if not fname.endswith(".meta.json"):
            continue
        try:
            with open(os.path.join(pipeline_dir, fname), "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue
        if meta.get("director_pipeline_id") == pid:
            sidecar_stem = fname[: -len(".meta.json")]
            media = meta.get("output_filename")
            if not (
                isinstance(media, str)
                and media == os.path.basename(media)
                and os.path.splitext(media)[0] == sidecar_stem
                and os.path.splitext(media)[1].lower()
                    in GENERATED_MEDIA_EXTENSIONS
                and os.path.isfile(os.path.join(pipeline_dir, media))
            ):
                media = (
                    None if sidecar_stem in ambiguous_media_bases
                    else base_to_media.get(sidecar_stem)
                )
            if media:
                names.add(media)
            else:
                # Orphan sidecar (media already gone) — remove it directly.
                try:
                    os.remove(os.path.join(pipeline_dir, fname))
                except OSError:
                    pass

    from services.win_safe_files import safe_delete, safe_join_under, favorites_lock
    deleted = 0
    deferred = 0
    errors = []
    cleanup_blocked = False
    for name in sorted(names):
        # State filenames are relative; contain them to the pipeline folder
        # (symlink-resolving join) so a tampered state file cannot reach
        # outside it.
        target = safe_join_under(pipeline_dir, name)
        if target is None:
            errors.append(f"skipped suspicious path: {name}")
            cleanup_blocked = True
            continue
        # retries=1: bulk sweep — locked files go straight to the
        # trash-rename path instead of sleeping through backoff per file.
        result = safe_delete(target, retries=1)
        if result.get("deferred"):
            deferred += 1
        elif result.get("deleted"):
            deleted += 1
        elif result.get("reason") == "locked":
            errors.append(name)
            cleanup_blocked = True
            # Preserve ownership companions so a later retry can still find
            # and safely remove this media.
            continue
        elif not result.get("deleted") and result.get("reason") != "not_found":
            errors.append(name)
            cleanup_blocked = True
            continue
        artifact_base = os.path.splitext(target)[0]
        # WGP may write metadata JSON or an alpha-frame ZIP beside the media
        # without registering those companions in its gallery list. Removing
        # them with their owned media prevents cancelled window artifacts from
        # accumulating invisibly.
        for companion_ext in (".meta.json", ".json", ".zip"):
            companion = artifact_base + companion_ext
            companion_result = safe_delete(companion, retries=1)
            if companion_result.get("reason") == "locked":
                errors.append(os.path.basename(companion))
                cleanup_blocked = True

    # Un-favorite everything that vanished (per-workspace .favorites.json).
    # Lock shared with launch.py's favorites endpoints — both sides do
    # read-modify-write on the same file from threadpool handlers.
    with favorites_lock:
        fav_path = os.path.join(pipeline_dir, ".favorites.json")
        if os.path.isfile(fav_path):
            try:
                with open(fav_path, "r", encoding="utf-8") as f:
                    favs = json.load(f)
                if isinstance(favs, list):
                    kept = [n for n in favs if n not in names]
                    if len(kept) != len(favs):
                        with open(fav_path, "w", encoding="utf-8") as f:
                            json.dump(sorted(kept), f)
            except Exception:
                pass

    # Current rerun slices are unique and cleaned in rerun_clip_video. Sweep
    # any historical/crash leftovers only when this was the folder's last
    # pipeline, because older names were not pipeline-scoped.
    try:
        others = [n for n in os.listdir(pipeline_dir)
                  if n.startswith(_PIPELINE_FILE_PREFIX) and n.endswith(".json")
                  and n != os.path.basename(filepath)]
        if not others:
            for n in os.listdir(pipeline_dir):
                if n.startswith("_rerun_audio_") and n.endswith(".wav"):
                    safe_delete(os.path.join(pipeline_dir, n))
    except OSError:
        pass

    delete_error = None
    if cleanup_blocked:
        # The state file is the recovery marker for retrying a partial delete.
        # Never erase it while owned media or companions are still locked.
        state_removed = False
        delete_error = "media_locked"
    else:
        state_result = safe_delete(filepath, retries=1)
        state_removed = bool(state_result.get("deleted")) or (
            state_result.get("reason") == "not_found"
        )
        if not state_removed:
            errors.append("state file is locked")
            delete_error = "state_file_locked"
    if state_removed:
        with _pipeline_lock:
            _pipelines.pop(pid, None)

    try:
        from services.search_index import get_search_index
        get_search_index().invalidate()
    except Exception:
        pass

    return {
        "ok": state_removed,
        **({"error": delete_error} if delete_error else {}),
        "dir": pipeline_dir, "media_total": len(names),
        "media_deleted": deleted, "media_deferred": deferred, "errors": errors,
    }


@_exclusive_pipeline_operation
def rerun_clip_image(out_dir: str, pid: str, clip_index: int, prompt_override: str = None) -> dict:
    return _rerun_clip_image_impl(out_dir, pid, clip_index, prompt_override)


def _rerun_clip_image_impl(out_dir: str, pid: str, clip_index: int, prompt_override: str = None) -> dict:
    """Re-generate the start image for a single clip. Returns {job_id, filename} or raises."""
    state = load_pipeline_state(out_dir, pid)
    if not state:
        raise ValueError(f"Pipeline {pid} not found")
    clips = state.get("clips", [])
    if clip_index < 0 or clip_index >= len(clips):
        raise ValueError(f"Clip index {clip_index} out of range (0-{len(clips)-1})")

    clip = clips[clip_index]
    prompt = prompt_override or clip.get("image_prompt", "")
    if not prompt:
        raise ValueError("No image prompt for this clip")

    # Reference art-style lock: reruns re-apply the detected style prefix
    # (the pipeline prepends it at generation time, so the saved
    # image_prompt does not carry it). Motion-effect strip mirrors
    # _gen_image for the same reason.
    prompt = _strip_motion_effects(prompt)
    _style_prefix = _style_prefix_for((state.get("_params_snapshot") or {}).get("_reference_style") or "")
    if _style_prefix and not prompt.lower().startswith("maintain the same"):
        prompt = _style_prefix + prompt

    # Get image gen params from the saved pipeline state
    image_model = state.get("image_model") or "flux2_klein_9b"
    image_loras = state.get("image_loras") or {}
    image_params = state.get("image_params") or {}
    validation_params = _director_params_from_saved_state(state)
    validation_params["image_model"] = image_model
    _validate_director_models(validation_params, stages=("image",))

    # Determine the output directory before resolving the generated anchor:
    # unlike the user's upload path, that anchor is stored as a basename in
    # the pipeline workspace so saved pipelines remain portable.
    pipeline_file = _find_pipeline_file(out_dir, pid)
    clip_out_dir = os.path.dirname(pipeline_file) if pipeline_file else out_dir

    user_ref_path = state.get("reference_image_path") or ""
    ref_path = user_ref_path if os.path.isfile(user_ref_path) else ""
    persisted_anchor = state.get("generated_reference_image_filename") or ""
    anchor_to_persist = ""
    if (
        not ref_path
        and persisted_anchor
        and os.path.basename(persisted_anchor) == persisted_anchor
    ):
        candidate = os.path.join(clip_out_dir, persisted_anchor)
        if os.path.isfile(candidate):
            ref_path = candidate

    # Backward-compatible recovery for pipelines saved before generated
    # anchors were persisted: a valid first clip image is the safest visual
    # identity reference available.
    if not ref_path:
        for saved_clip in clips:
            saved_start = saved_clip.get("start_image_filename") or ""
            if not saved_start or os.path.basename(saved_start) != saved_start:
                continue
            candidate = os.path.join(clip_out_dir, saved_start)
            if os.path.isfile(candidate):
                ref_path = candidate
                anchor_to_persist = saved_start
                break

    # Build refs: main + character + location
    all_refs = []
    seen_refs = set()
    if ref_path:
        resolved_ref = os.path.normcase(os.path.realpath(ref_path))
        seen_refs.add(resolved_ref)
        all_refs.append(ref_path)
    for cp in (state.get("character_ref_paths") or []):
        resolved = os.path.normcase(os.path.realpath(cp)) if cp else ""
        if cp and os.path.isfile(cp) and resolved not in seen_refs:
            seen_refs.add(resolved)
            all_refs.append(cp)
    for lp in (state.get("location_ref_paths") or []):
        resolved = os.path.normcase(os.path.realpath(lp)) if lp else ""
        if lp and os.path.isfile(lp) and resolved not in seen_refs:
            seen_refs.add(resolved)
            all_refs.append(lp)
    all_refs = _limit_director_image_refs(
        image_model,
        all_refs,
        pid=pid,
    )

    gen_params = {
        "model_type": image_model,
        "prompt": prompt,
        "image_refs": all_refs,
        "image_mode": 1,
        "image_prompt_type": "",
        "num_inference_steps": image_params.get("num_inference_steps", 8),
        "guidance_scale": image_params.get("guidance_scale", 1),
        # A legacy no-reference pipeline must bootstrap with plain T2I.  Once
        # this image is saved below it becomes the durable anchor for every
        # later clip rerun.
        "video_prompt_type": _director_image_prompt_type(image_model, all_refs),
        "resolution": image_params.get("resolution", "1280x720"),
        "seed": -1,
        "settings_version": 2.52,
        "generation_mode": "image",
        "repeat_generation": 1,
        "negative_prompt": "",
        "video_length": 1,
        "activated_loras": image_loras.get("activated_loras", []),
        "loras_multipliers": " ".join(
            m.split(";")[0] for m in (image_loras.get("loras_multipliers", "") or "").split(" ") if m
        ),
        "_director_pipeline_id": pid,
        "_director_clip_index": clip_index,
        "_director_detached_operation": True,
    }
    with _pipeline_lock:
        repair_control = _pipeline_repairs.get(pid)
        repair_operation_id = (
            repair_control.get("operation_id") if repair_control else None
        )
    if repair_operation_id:
        gen_params["_director_repair_operation_id"] = repair_operation_id

    output_files = _submit_and_wait(gen_params, timeout_s=600, out_dir=clip_out_dir)
    new_filename = output_files[0] if output_files else ""

    if not new_filename:
        raise RuntimeError(
            "Start-image generation completed without a recorded output."
        )

    if not ref_path:
        anchor_to_persist = new_filename

    # Update the saved pipeline state
    def _update(s):
        s["clips"][clip_index]["start_image_filename"] = new_filename
        # A video generated from the previous start image is still useful
        # history, but it no longer represents this clip's current inputs.
        # Keep its filename for playback/ownership and mark it for regeneration.
        s["clips"][clip_index]["video_stale"] = bool(
            s["clips"][clip_index].get("video_filename")
        )
        if prompt_override:
            s["clips"][clip_index]["image_prompt"] = prompt_override
        if anchor_to_persist:
            s["generated_reference_image_filename"] = anchor_to_persist
            snapshot = s.get("_params_snapshot")
            if isinstance(snapshot, dict):
                snapshot["generated_reference_image_filename"] = (
                    anchor_to_persist
                )
    updated_state = _update_saved_pipeline(out_dir, pid, _update)
    if updated_state:
        _sync_live_pipeline_clip_state(pid, updated_state)

    return {"filename": new_filename, "clip_index": clip_index}


def _slice_audio_segment(src_path: str, start_sec: float, duration_sec: float, dst_path: str) -> None:
    """Cut [start, start+duration] out of the source audio with ffmpeg.

    Mirrors shared/utils/audio_video.py's plain-subprocess ffmpeg usage.
    Output is normalized wav so the generation's audio loader never has to
    care what container the song came in.
    """
    import subprocess
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, float(start_sec)):.3f}",
        "-t", f"{max(0.1, float(duration_sec)):.3f}",
        "-i", src_path,
        "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
        dst_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _audio_timeline_start(planned_clips: list[dict]) -> float:
    """Return the source-audio time represented by video frame zero."""
    if not planned_clips:
        return 0.0
    try:
        start_sec = float((planned_clips[0] or {}).get("start", 0) or 0)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(start_sec) or start_sec <= 0:
        return 0.0
    return start_sec


def _director_reference_label(params: dict, kind: str, index: int) -> str:
    """Return a stable, human-readable role for an H3 Director reference."""

    labels = params.get(f"{kind}_ref_labels") or []
    if index < len(labels) and str(labels[index] or "").strip():
        return str(labels[index]).strip()
    if kind == "character":
        characters = params.get("characters") or []
        if index < len(characters):
            character = characters[index]
            if isinstance(character, dict):
                name = str(character.get("name") or "").strip()
                if name:
                    return name
    noun = "character" if kind == "character" else "location"
    return f"{noun} {index + 1}"


def _director_h3_reference_manifest(
    params: dict,
    clip_image_path: str | None,
    *,
    out_dir: str,
    drive_audio_path: str | None = None,
    clip_plan: dict | None = None,
) -> list[dict]:
    """Compile Director assets into one Ref2VA manifest for a single shot.

    When present, a generated shot image is a soft composition/cast reference,
    not a fixed first frame. In the normal Ref2VA workflow it is omitted and
    original character/location uploads are mapped directly. Audio roles are
    explicit because H3 treats a song or dialogue timeline very differently
    from a voice sample.
    """

    submitted_references = params.get("minimax_h3_references")
    if isinstance(submitted_references, list) and submitted_references:
        # The Director editor uses the exact same ordered manifest contract as
        # Studio. Keep that order so <Picture N>, <Video N>, and <Audio N>
        # continue to match what the user saw while planning the project.
        normalized = validate_reference_manifest(
            submitted_references,
            require_files=True,
            require_visual=False,
        )
        references, _drive_path, _drive_ordinal = (
            split_exact_drive_audio_reference(normalized)
        )

        if clip_plan is not None:
            from services.director.reference_inputs import select_director_shot_references

            references = select_director_shot_references(references, clip_plan, params)

        composition = str(clip_image_path or "").strip()
        if composition and os.path.isfile(composition):
            composition_real = os.path.normcase(os.path.abspath(composition))
            already_present = any(
                str(reference.get("type") or "").lower() == "image"
                and os.path.normcase(
                    os.path.abspath(str(reference.get("path") or ""))
                ) == composition_real
                for reference in references
                if reference.get("path")
            )
            if not already_present:
                image_count = sum(
                    reference.get("type") == "image"
                    for reference in references
                )
                if len(references) >= 12 or image_count >= 9:
                    raise ValueError(
                        "H3 Omni Director cannot add this shot's composition "
                        "image because the ordered reference manifest is full. "
                        "Remove one image/reference or choose None for the "
                        "Director image model."
                    )
                references.append({
                    "type": "image",
                    "path": composition,
                    "role": (
                        "the intended composition, cast placement, wardrobe, "
                        "and setting for this shot"
                    ),
                    "image_intent": "composition",
                })

        return validate_reference_manifest(
            references,
            require_files=True,
            require_visual=True,
        )

    images: list[dict] = []
    seen_images: set[str] = set()

    def add_image(path: str, role: str, intent: str) -> None:
        if len(images) >= 9:
            return
        candidate = str(path or "").strip()
        if not candidate or not os.path.isfile(candidate):
            return
        normalized = os.path.normcase(os.path.abspath(candidate))
        if normalized in seen_images:
            return
        seen_images.add(normalized)
        images.append({
            "type": "image",
            "path": candidate,
            "role": role,
            "image_intent": intent,
        })

    add_image(
        clip_image_path,
        "the intended composition, cast placement, wardrobe, and setting for this shot",
        "composition",
    )

    primary_reference = str(params.get("reference_image_path") or "").strip()
    if not primary_reference:
        generated_anchor = str(
            params.get("generated_reference_image_filename") or ""
        ).strip()
        if generated_anchor and os.path.basename(generated_anchor) == generated_anchor:
            primary_reference = os.path.join(out_dir, generated_anchor)
    add_image(
        primary_reference,
        "the primary cast identity and appearance",
        "identity",
    )

    for index, path in enumerate(params.get("character_ref_paths") or []):
        label = _director_reference_label(params, "character", index)
        add_image(
            path,
            f"the identity and appearance of {label}",
            "identity",
        )
    for index, path in enumerate(params.get("location_ref_paths") or []):
        label = _director_reference_label(params, "location", index)
        add_image(
            path,
            f"the environment and location named {label}",
            "scene",
        )

    references: list[dict] = list(images)
    if drive_audio_path and os.path.isfile(drive_audio_path):
        references.append({
            "type": "audio",
            "path": drive_audio_path,
            "role": "the exact performance and timing for this shot",
            "audio_intent": "drive",
        })

    voice_reference = str(params.get("voice_reference") or "").strip()
    if voice_reference and os.path.isfile(voice_reference):
        drive_normalized = (
            os.path.normcase(os.path.abspath(drive_audio_path))
            if drive_audio_path else ""
        )
        voice_normalized = os.path.normcase(os.path.abspath(voice_reference))
        if voice_normalized != drive_normalized:
            voice_role = str(params.get("voice_reference_role") or "").strip()
            if not voice_role:
                voice_role = _director_reference_label(params, "character", 0)
            references.append({
                "type": "audio",
                "path": voice_reference,
                "role": f"the voice of {voice_role}",
                "audio_intent": "voice",
            })
    return validate_reference_manifest(
        references,
        require_files=True,
        require_visual=True,
    )


def _director_same_logical_scene(
    first_plan: dict,
    first_clip: dict,
    second_plan: dict,
    second_clip: dict,
) -> bool:
    """Whether adjacent bounded shots should share a final-frame handoff."""

    # Native H3 planning can deliberately mark a pair as one uninterrupted
    # shot continued across the model's duration boundary. Only that explicit
    # strategy may use the true final frame as the next start frame; ordinary
    # same-scene editorial cuts remain independent renders.
    first_group = str(
        first_clip.get("_director_continuity_group")
        or first_plan.get("_director_continuity_group")
        or ""
    ).strip()
    second_group = str(
        second_clip.get("_director_continuity_group")
        or second_plan.get("_director_continuity_group")
        or ""
    ).strip()
    second_strategy = str(
        second_clip.get("_director_continuity_strategy")
        or second_plan.get("_director_continuity_strategy")
        or ""
    ).strip().lower()
    if (
        first_group
        and first_group == second_group
        and second_strategy == "extend_previous"
    ):
        return True

    first_sources = (
        first_clip.get("_director_source_clip_indices")
        or first_plan.get("_director_source_clip_indices")
        or []
    )
    second_sources = (
        second_clip.get("_director_source_clip_indices")
        or second_plan.get("_director_source_clip_indices")
        or []
    )
    try:
        shared = set(int(value) for value in first_sources) & set(
            int(value) for value in second_sources
        )
    except (TypeError, ValueError):
        return False
    if not shared:
        return False
    try:
        first_segment = int(first_clip.get("_director_segment_index", 0) or 0)
        second_segment = int(second_clip.get("_director_segment_index", 0) or 0)
    except (TypeError, ValueError):
        return True
    return second_segment == first_segment + 1


def _extract_director_continuation_frame(
    video_path: str,
    destination: str,
) -> str:
    """Write the true final frame of one bounded H3 segment as a PNG."""

    return _extract_director_boundary_frame(
        video_path, destination, edge="last",
    )


def _extract_director_boundary_frame(
    video_path: str,
    destination: str,
    *,
    edge: str,
    trim_start_sec: object = 0,
    trim_end_sec: object = None,
) -> str:
    """Extract the first or last frame of a selected neighboring take."""
    if edge not in {"first", "last"}:
        raise ValueError("Director boundary frame must be first or last.")

    import decord
    from PIL import Image as PILImage

    reader = decord.VideoReader(video_path)
    try:
        frame_count = len(reader)
        if frame_count <= 0:
            raise ValueError("video contains no frames")
        frame_index = 0 if edge == "first" else frame_count - 1
        fps = float(reader.get_avg_fps() or 0)
        if fps > 0 and edge == "first" and trim_start_sec is not None:
            frame_index = round(float(trim_start_sec) * fps)
        if fps > 0 and edge == "last" and trim_end_sec is not None:
            frame_index = round(float(trim_end_sec) * fps) - 1
        frame_index = min(frame_count - 1, max(0, frame_index))
        frame = reader[frame_index].asnumpy()
    finally:
        del reader
    PILImage.fromarray(frame).save(destination)
    return destination


def _quantize_clip_frame_schedule(
    requested_frames: list[float], min_frames: int, latent_size: int,
) -> list[int]:
    """Match Director's carried rounding for a sequence of clip lengths."""
    latent_size = max(1, int(latent_size or 1))
    min_frames = max(1, int(min_frames or 1))
    carried: list[int] = []
    carry = 0.0
    for frame_count in requested_frames:
        target = float(frame_count) + carry
        quantized = max(
            round((target - 1) / latent_size) * latent_size + 1,
            min_frames,
        )
        carry = target - quantized
        carried.append(int(quantized))
    return carried


@_exclusive_pipeline_operation
def rerun_clip_video(out_dir: str, pid: str, clip_index: int, prompt_override: str = None, *, expected_take: Optional[dict] = None) -> dict:
    if expected_take is not None:
        from services.production_review import director_take_signature
        state = load_pipeline_state(out_dir, pid)
        clips = (state or {}).get("clips") or []
        if not isinstance(expected_take, dict) or clip_index < 0 or clip_index >= len(clips):
            raise ValueError("The inspected Director take no longer exists")
        filename = clips[clip_index].get("video_filename")
        state_path = _find_pipeline_file(out_dir, pid)
        selected = os.path.realpath(os.path.join(os.path.dirname(state_path), os.path.basename(filename))) if state_path and filename else None
        if (clips[clip_index].get("video_stale") or director_take_signature(state, clip_index) != expected_take.get("signature")
                or not selected or selected != os.path.realpath(str(expected_take.get("path") or ""))):
            raise ValueError("Director take or settings changed after review; inspect the current take before polishing")
        digest = hashlib.sha256()
        with open(selected, "rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_take.get("fingerprint"):
            raise ValueError("Director media changed after review; inspect the current take before polishing")
    return _rerun_clip_video_impl(out_dir, pid, clip_index, prompt_override)


def _rerun_clip_video_impl(out_dir: str, pid: str, clip_index: int, prompt_override: str = None) -> dict:
    """Re-generate the video for a single clip. Returns {job_id, filename} or raises."""
    state = load_pipeline_state(out_dir, pid)
    if not state:
        raise ValueError(f"Pipeline {pid} not found")
    clips = state.get("clips", [])
    if clip_index < 0 or clip_index >= len(clips):
        raise ValueError(f"Clip index {clip_index} out of range (0-{len(clips)-1})")

    clip = clips[clip_index]
    previous_source_snapshot = _director_anchor_source_snapshot(
        clip, clip_index,
    )
    display_clip_number = clip_index + 1
    prompt = prompt_override or clip.get("video_prompt", "")
    if not prompt:
        raise ValueError("No video prompt for this clip")

    snapshot = state.get("_params_snapshot") or {}
    video_model = state.get("video_model") or "ltx2_22B_distilled_1_1"
    prompt_plan = {
        "video_prompt": prompt,
        "_director_prompt_user_edited": prompt_override is not None or bool(clip.get("_director_prompt_user_edited")),
        "_director_h3_source_prompt": (
            prompt
            if prompt_override is not None
            else clip.get("_director_h3_source_prompt") or prompt
        ),
        "_director_h3_compiled_prompt": (
            "" if prompt_override is not None
            else clip.get("_director_h3_compiled_prompt") or prompt
        ),
        "_director_dialogue_beats": (
            [] if prompt_override is not None
            else clip.get("_director_dialogue_beats", []) or []
        ),
        "_director_subjects_on_screen": (
            clip.get("_director_subjects_on_screen", []) or []
        ),
        "_director_duration_sec": clip.get("_director_duration_sec"),
        "_director_authored_duration_sec": clip.get(
            "_director_authored_duration_sec"
        ),
        "_director_h3_prompt_mode": clip.get("_director_h3_prompt_mode"),
        "_director_h3_model_family": clip.get("_director_h3_model_family"),
        "_director_speaker_registry": clip.get("_director_speaker_registry") or {},
        "_director_project_context": (
            clip.get("_director_project_context")
            or state.get("scene_description")
            or snapshot.get("scene_description")
            or ""
        ),
        "_director_visual_style": clip.get("_director_visual_style", ""),
        "_director_opening_blocking": clip.get("_director_opening_blocking", ""),
        "_director_closing_blocking": clip.get("_director_closing_blocking", ""),
        "_director_audio_plan": clip.get("_director_audio_plan") or {},
        "_director_audio_policy": clip.get("_director_audio_policy"),
        "_director_dialogue_manifest_authoritative": clip.get("_director_dialogue_manifest_authoritative"),
        "_director_source_contract": clip.get("_director_source_contract"),
        "_director_music_narrative": clip.get("_director_music_narrative"),
        "_director_music_arc": clip.get("_director_music_arc"),
        "_director_source_event_ids": clip.get("_director_source_event_ids"),
        "_director_physical_state": clip.get("_director_physical_state"),
    }
    _apply_h3_music_audio_contract(
        video_model, [prompt_plan],
        {
            **snapshot,
            "pipeline_type": state.get("pipeline_type") or snapshot.get("pipeline_type") or "music_video",
            "scene_description": prompt_override if prompt_override is not None else snapshot.get("scene_description", ""),
        },
    )

    def preflight_rerun(**preflight_options):
        try:
            return _preflight_h3_director_prompts(
                video_model,
                [prompt_plan],
                pid=pid,
                **preflight_options,
            )
        except ValueError as error:
            # The compiler numbers this one-item list from Shot 1. Surface the
            # selected pipeline clip number so its diagnostic matches the
            # Editor/API index the user reran.
            detail = re.sub(
                r"^(?:Shot|Clip)\s+\d+\s*:\s*",
                "",
                str(error),
                count=1,
                flags=re.IGNORECASE,
            )
            raise ValueError(
                f"Director clip {display_clip_number} H3 prompt preflight "
                f"failed: {detail}"
            ) from error

    preflight_rerun()
    prompt = prompt_plan["video_prompt"]
    video_loras = state.get("video_loras") or {}
    video_params = state.get("video_params") or {}
    shot_image_policy = _saved_pipeline_shot_image_policy(state)
    uses_shot_images = _uses_recorded_shot_images(snapshot, shot_image_policy)
    validation_params = _director_params_from_saved_state(state)
    validation_params["video_model"] = video_model
    _validate_director_models(validation_params, stages=("video",))

    # Determine the output directory
    pipeline_file = _find_pipeline_file(out_dir, pid)
    clip_out_dir = os.path.dirname(pipeline_file) if pipeline_file else out_dir

    # Generated and explicitly reviewed per-scene images retain the strict
    # conditioning contract, even when the image generator is disabled.
    start_path = ""
    start_from_previous = clip.get("start_from_previous") is True
    end_on_next = clip.get("end_on_next") is True
    if uses_shot_images and not start_from_previous:
        start_img = clip.get("start_image_filename")
        if _invalid_saved_media_numbers(
            [start_img], 1, clip_out_dir, "image",
        ):
            raise ValueError(
                "This clip has no valid start image. Regenerate its start image "
                "before regenerating video."
            )
        start_path = os.path.join(clip_out_dir, start_img)

    # Reconstruct the SAME carried frame schedule used by a full Director run.
    # Generators only accept lengths on a model-specific latent lattice. A
    # standalone rerun previously floored this one clip independently, losing
    # as many as latent_size-1 frames every time (over a second on a 32-frame
    # lattice). Those losses shifted every later cut against the soundtrack.
    fps = snapshot.get("fps", 16)
    model_def = {}
    try:
        model_def = _wgp.get_model_def(video_model) or {}
        if model_def and model_def.get("fps"):
            fps = model_def["fps"]
    except Exception:
        pass
    rerun_strengths = {
        "video_model": video_model,
        "video_params": video_params,
        "audio_scale": snapshot.get("audio_scale"),
    }
    _normalize_director_media_strengths(
        rerun_strengths,
        model_def=model_def,
    )
    video_params = rerun_strengths["video_params"]
    rerun_audio_scale = rerun_strengths.get("audio_scale")
    try:
        fps = float(fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("invalid fps")
    except (TypeError, ValueError):
        fps = 16.0
    director_strategy = video_strategy(model_def)
    execution_profile = _saved_director_video_execution_profile(
        state,
        model_def=model_def,
    )
    try:
        min_frames, _, latent_size = _wgp.get_model_min_frames_and_step(video_model)
    except Exception:
        min_frames, latent_size = 17, 8

    boundary_anchor_sources = []
    end_path = ""

    def materialize_boundary_anchor(source_index: int, edge: str) -> str:
        source_clip = clips[source_index]
        if source_clip.get("video_stale"):
            raise ValueError(
                f"Shot {source_index + 1} changed after its last render. "
                "Regenerate that shot before using it as a frame anchor."
            )
        source_filename = source_clip.get("video_filename")
        if _invalid_saved_media_numbers(
            [source_filename], 1, clip_out_dir, "video",
        ):
            raise ValueError(
                f"Shot {source_index + 1} has no current rendered take to use "
                "as a frame anchor. Render that shot first."
            )
        pid_token = re.sub(r"[^A-Za-z0-9_-]", "_", pid)[:32]
        destination = os.path.join(
            clip_out_dir,
            f"_director_anchor_{pid_token}_c{clip_index}_{edge}_"
            f"{uuid.uuid4().hex[:8]}.png",
        )
        _extract_director_boundary_frame(
            os.path.join(clip_out_dir, source_filename),
            destination,
            edge=edge,
            trim_start_sec=source_clip.get("trim_start_sec", 0),
            trim_end_sec=source_clip.get("trim_end_sec"),
        )
        source_snapshot = _director_anchor_source_snapshot(
            source_clip, source_index,
        )
        source_snapshot.update({
            "edge": edge,
            "anchor_filename": os.path.basename(destination),
        })
        boundary_anchor_sources.append(source_snapshot)
        return destination

    if start_from_previous:
        if (
            director_strategy != BOUNDED_START_END
            or "S" not in str(model_def.get("image_prompt_types_allowed") or "")
        ):
            raise ValueError(
                "This video model does not support a neighboring first/last "
                "frame as a start anchor."
            )
        if clip_index <= 0:
            raise ValueError("The opening shot has no previous shot to anchor from.")
        start_path = materialize_boundary_anchor(clip_index - 1, "last")

    if end_on_next:
        if (
            director_strategy != BOUNDED_START_END
            or "E" not in str(model_def.get("image_prompt_types_allowed") or "")
        ):
            raise ValueError(
                "This video model does not support a neighboring first/last "
                "frame as an end anchor."
            )
        if clip_index + 1 >= len(clips):
            raise ValueError("The final shot has no next shot to anchor to.")

    requested_frames = []
    planned_clips = []
    for saved_clip in clips:
        saved_plan = saved_clip.get("planned_clip") or {}
        planned_clips.append(saved_plan)
        try:
            saved_duration = float(saved_plan.get("duration_sec") or 0)
        except (TypeError, ValueError):
            saved_duration = 0.0
        if saved_duration <= 0:
            try:
                saved_duration = float(saved_plan.get("end", 0) or 0) - float(
                    saved_plan.get("start", 0) or 0
                )
            except (TypeError, ValueError):
                saved_duration = 0.0
        if saved_plan.get("music_timing_version") == 1:
            frame_count = int(saved_plan["duration_frames"])
        elif saved_duration > 0:
            frame_count = round(saved_duration * fps)
        else:
            try:
                frame_count = int(saved_plan.get("duration_frames") or 0)
            except (TypeError, ValueError):
                frame_count = 0
            if frame_count <= 0:
                frame_count = round(20 * fps)
        requested_frames.append(max(
            frame_count, round(5 * fps),
        ))
    if director_strategy in {BOUNDED_START_END, OMNI_REFERENCE} or all(c.get("music_timing_version") == 1 for c in planned_clips):
        frame_schedule = []
        maximum_frames = int(
            execution_profile.get("effective_max_frames")
            or model_def.get("frames_maximum")
            or 345
        )
        frame_step = int(model_def.get("frames_steps") or 17)
        for index, saved_clip in enumerate(clips):
            saved_plan = saved_clip.get("planned_clip") or {}
            try:
                frame_count = int(saved_plan.get("duration_frames") or 0)
            except (TypeError, ValueError):
                frame_count = 0
            if not (
                min_frames <= frame_count <= maximum_frames
                and (frame_count - min_frames) % max(1, frame_step) == 0
            ):
                raise ValueError(
                    f"Saved shot {index + 1} does not have a valid native "
                    f"{video_model} duration within this project's "
                    f"{maximum_frames}-frame one-pass limit. Re-plan this "
                    "older project before rerunning it."
                )
            validate_director_execution_frames(
                execution_profile,
                frame_count,
                label=f"Saved Director shot {index + 1}",
            )
            frame_schedule.append(frame_count)
        _validate_saved_profile_for_current_hardware(
            state,
            execution_profile,
            model_def,
            frame_schedule,
        )
    else:
        frame_schedule = _quantize_clip_frame_schedule(
            requested_frames, min_frames, latent_size,
        )
    video_length = frame_schedule[clip_index]
    native_window_frames = _director_native_window_frames(
        video_model,
        model_def,
        fps=fps,
        min_frames=min_frames,
        latent_size=latent_size,
    )
    try:
        saved_window_count = int(clip.get("window_count", 1) or 1)
    except (TypeError, ValueError):
        saved_window_count = 1
    clip_uses_planned_windows = (
        saved_window_count > 1 or bool(clip.get("keyframe_prompts"))
    )
    if director_strategy != ROLLING_WINDOW:
        rerun_window_frames = video_length
    elif (
        native_window_frames is not None
        and (
            not model_def.get("custom_frames_injection")
            or clip_uses_planned_windows
        )
    ):
        rerun_window_frames = native_window_frames
    else:
        rerun_window_frames = video_length + latent_size + 1
    print(
        f"[Pipeline {pid}] Clip {display_clip_number} rerun frame budget: "
        f"{video_length} frames at {fps:g} fps ({video_length / fps:.3f}s)"
    )

    continuation_path = None
    if (
        director_strategy == BOUNDED_START_END
        and not uses_shot_images
        and not start_from_previous
        and clip_index > 0
    ):
        previous_clip = clips[clip_index - 1]
        if _director_same_logical_scene(
            previous_clip,
            previous_clip.get("planned_clip") or {},
            clip,
            clip.get("planned_clip") or {},
        ):
            previous_video = previous_clip.get("video_filename")
            if _invalid_saved_media_numbers(
                [previous_video], 1, clip_out_dir, "video",
            ):
                raise ValueError(
                    "This shot continues the preceding H3 segment. "
                    "Regenerate the preceding video clip first."
                )
            pid_token = re.sub(r"[^A-Za-z0-9_-]", "_", pid)[:32]
            continuation_path = os.path.join(
                clip_out_dir,
                f"_director_h3_continue_{pid_token}_c{clip_index}_"
                f"{uuid.uuid4().hex[:8]}.png",
            )
            _extract_director_continuation_frame(
                os.path.join(clip_out_dir, previous_video),
                continuation_path,
            )
            start_path = continuation_path

    gen_params = {
        "model_type": video_model,
        "prompt": prompt,
        "image_mode": 0,
        "image_prompt_type": (
            "" if director_strategy == OMNI_REFERENCE
            else "S" if start_path
            else ""
        ),
        "num_inference_steps": video_params.get("num_inference_steps", 8),
        "guidance_scale": video_params.get("guidance_scale", 1),
        "input_video_strength": video_params.get("input_video_strength", 1.0),
        "resolution": (
            execution_profile.get("normalized_resolution")
            or video_params.get("resolution", "1280x720")
        ),
        "video_length": video_length,
        # Match the full Director run: LTX-2 may use one expanded window for
        # an ordinary shot, while other story models retain their native
        # rolling-window length. _submit_and_wait returns the final cumulative
        # output, so a multi-window rerun still records the complete clip.
        "sliding_window_size": rerun_window_frames,
        "seed": -1,
        "settings_version": 2.52,
        "generation_mode": "video",
        "repeat_generation": 1,
        "negative_prompt": "",
        "activated_loras": video_loras.get("activated_loras", []),
        "loras_multipliers": " ".join(
            m.split(";")[0] for m in (video_loras.get("loras_multipliers", "") or "").split(" ") if m
        ),
        "_director_pipeline_id": pid,
        "_director_clip_index": clip_index,
        "_director_video_strategy": director_strategy,
        "_director_shot_image_policy": shot_image_policy,
        "_director_detached_operation": True,
    }
    _apply_director_h3_optimizations(
        gen_params,
        video_params,
        execution_profile,
    )
    with _pipeline_lock:
        repair_control = _pipeline_repairs.get(pid)
        repair_operation_id = (
            repair_control.get("operation_id") if repair_control else None
        )
    if repair_operation_id:
        gen_params["_director_repair_operation_id"] = repair_operation_id
    if start_path and director_strategy != OMNI_REFERENCE:
        gen_params["image_start"] = start_path
    if (
        not end_on_next
        and uses_shot_images
        and director_strategy == BOUNDED_START_END
        and clip_index + 1 < len(clips)
    ):
        next_clip = clips[clip_index + 1]
        first_plan = clip.get("planned_clip") or {}
        second_plan = next_clip.get("planned_clip") or {}
        if first_plan.get("music_timing_version") != 1 and _director_same_logical_scene(clip, first_plan, next_clip, second_plan):
            next_image = next_clip.get("start_image_filename")
            next_path = os.path.join(clip_out_dir, next_image) if next_image else ""
            if next_path and os.path.isfile(next_path):
                gen_params["image_end"] = next_path
                gen_params["image_prompt_type"] = "SE"

    # Soundtrack conditioning. The original pipeline run passes the FULL
    # song as audio_guide (audio_prompt_type "A") and wgp slices it across
    # clips internally — a single-clip rerun gets none of that context, so
    # without this block the model invents its own audio and the
    # regenerated clip no longer matches the music video's soundtrack.
    # Slice the song to this clip's window and condition on it, mirroring
    # the segment the clip was originally generated against.
    pipeline_type = state.get("pipeline_type") or snapshot.get("pipeline_type") or "music_video"
    audio_path = snapshot.get("audio_path") or ""
    audio_origin_frames = round(_audio_timeline_start(planned_clips) * fps)
    clip_start = (
        audio_origin_frames + sum(frame_schedule[:clip_index])
    ) / fps
    clip_duration_sec = video_length / fps
    if planned_clips[clip_index].get("music_timing_version") == 1:
        from services.director_music_timing import music_output_trim
        clip_start = float(planned_clips[clip_index]["start"])
        gen_params["trim_tail_frames"] = music_output_trim(video_length, planned_clips[clip_index]["output_frames"])
    gen_params["_director_clip_audio_source_path"] = (
        audio_path if audio_path and os.path.isfile(audio_path) else ""
    )
    gen_params["_director_clip_audio_start_sec"] = float(clip_start)
    slice_path = None
    vocal_slice_path = None
    has_story_drive_audio = bool(snapshot.get("_director_omni_drive_audio"))
    if (
        director_strategy == OMNI_REFERENCE
        and pipeline_type != "short_film_story"
        and (not audio_path or not os.path.isfile(audio_path))
    ):
        raise ValueError(
            "This H3 Omni project no longer has its source soundtrack or "
            "dialogue audio. Restore that file before rerunning the clip."
        )
    if (
        (pipeline_type != "short_film_story" or has_story_drive_audio)
        and audio_path
        and os.path.isfile(audio_path)
    ):
        pid_token = re.sub(r"[^A-Za-z0-9_-]", "_", pid)[:32]
        slice_path = os.path.join(
            clip_out_dir,
            f"_rerun_audio_{pid_token}_c{clip_index}_{uuid.uuid4().hex[:8]}.wav",
        )
        try:
            _slice_audio_segment(
                audio_path, clip_start, clip_duration_sec, slice_path,
            )
            gen_params["audio_prompt_type"] = (
                "AD" if director_strategy == OMNI_REFERENCE else "A"
            )
            gen_params["audio_guide"] = slice_path
            vocal_source = _ltx25_vocal_conditioning_path(
                snapshot,
                model_def,
                pipeline_type=pipeline_type,
            )
            if vocal_source:
                vocal_slice_path = os.path.join(
                    clip_out_dir,
                    f"_rerun_vocals_{pid_token}_c{clip_index}_"
                    f"{uuid.uuid4().hex[:8]}.wav",
                )
                try:
                    _slice_audio_segment(
                        vocal_source,
                        clip_start,
                        clip_duration_sec,
                        vocal_slice_path,
                    )
                    gen_params["audio_conditioning_guide"] = (
                        vocal_slice_path
                    )
                except Exception as vocal_error:
                    if os.path.isfile(vocal_slice_path):
                        try:
                            os.remove(vocal_slice_path)
                        except OSError:
                            pass
                    vocal_slice_path = None
                    print(
                        f"[Pipeline {pid}] Clip {display_clip_number} vocal-stem "
                        "slice failed; falling back to the original song "
                        f"for visual conditioning: {vocal_error}"
                    )
            if rerun_audio_scale is not None:
                gen_params["audio_scale"] = rerun_audio_scale
            print(
                f"[Pipeline {pid}] Clip {display_clip_number} rerun conditioned "
                f"on song segment {float(clip_start):.3f}s-"
                f"{float(clip_start) + float(clip_duration_sec):.3f}s"
            )
        except Exception as e:
            if director_strategy == OMNI_REFERENCE:
                if slice_path and os.path.isfile(slice_path):
                    try:
                        os.remove(slice_path)
                    except OSError:
                        pass
                raise RuntimeError(
                    f"Could not prepare H3 Omni audio for clip {clip_index + 1}: {e}"
                ) from e
            print(
                f"[Pipeline {pid}] Clip {display_clip_number} audio slice failed; "
                f"regenerating without soundtrack conditioning: {e}"
            )

    if director_strategy == OMNI_REFERENCE:
        manifest_params = dict(snapshot)
        manifest_params.setdefault(
            "generated_reference_image_filename",
            state.get("generated_reference_image_filename"),
        )
        gen_params["minimax_h3_references"] = _director_h3_reference_manifest(
            manifest_params,
            start_path if uses_shot_images else None,
            out_dir=clip_out_dir,
            # The soundtrack slice is exact target audio through
            # audio_guide/AD above. Only identity, scene, composition, and
            # optional voice references belong in the Omni manifest.
            drive_audio_path=None,
            clip_plan={
                **prompt_plan,
                "_director_environment": clip.get("_director_environment"),
                "shot_reference_cast": clip.get("shot_reference_cast"),
            },
        )
        if not any(
            reference.get("type") in {"image", "video"}
            for reference in gen_params["minimax_h3_references"]
        ):
            raise ValueError(
                "This H3 Omni project no longer has a valid image or video "
                "reference. Restore an Omni visual reference before rerunning."
            )
        reference_detail = str(
            manifest_params.get("minimax_h3_reference_detail") or "match"
        ).strip().lower()
        gen_params["minimax_h3_reference_detail"] = (
            reference_detail if reference_detail in {"match", "max"} else "match"
        )

    from services.enhance_guides import model_architecture

    if model_architecture(video_model).lower().startswith("minimax_h3"):
        final_prompt_mode = (
            "ref2va"
            if director_strategy == OMNI_REFERENCE
            else "fl2va"
            if gen_params.get("image_end") or end_on_next
            else "i2va"
            if start_path
            else "t2va"
        )
        final_references = (
            [gen_params.get("minimax_h3_references") or []]
            if director_strategy == OMNI_REFERENCE
            else None
        )
        preflight_rerun(
            prompt_modes=[final_prompt_mode],
            durations=[clip_duration_sec],
            reference_manifests=final_references,
        )
        prompt = prompt_plan["video_prompt"]
        gen_params["prompt"] = prompt

    if gen_params.get("audio_guide"):
        rerun_prompts = _apply_ltx25_music_video_sync_contract(
            [gen_params.get("prompt", "")],
            video_model=video_model,
            model_def=model_def,
            pipeline_type=pipeline_type,
            audio_path=audio_path,
        )
        gen_params["prompt"] = rerun_prompts[0] if rerun_prompts else ""
        if _LTX25_MUSIC_VIDEO_SYNC_CONTRACT in gen_params["prompt"]:
            print(
                f"[Pipeline {pid}] LTX-2.5 source-audio lip-sync contract "
                f"applied to Dashboard clip {clip_index + 1}."
            )

    if end_on_next:
        end_path = materialize_boundary_anchor(clip_index + 1, "first")
        gen_params["image_end"] = end_path
        gen_params["image_prompt_type"] = "SE" if start_path else "E"

    try:
        output_files = _submit_and_wait(
            gen_params, timeout_s=3600, out_dir=clip_out_dir,
        )
    finally:
        if slice_path and os.path.isfile(slice_path):
            try:
                os.remove(slice_path)
            except OSError:
                pass
        if vocal_slice_path and os.path.isfile(vocal_slice_path):
            try:
                os.remove(vocal_slice_path)
            except OSError:
                pass
        if continuation_path and os.path.isfile(continuation_path):
            try:
                os.remove(continuation_path)
            except OSError:
                pass
    # Sliding-window generations save CUMULATIVE progress files (each save
    # is the video so far) — the LAST file is the complete clip. With the
    # single-window sizing above there is normally exactly one file, but
    # taking the last is correct in every case; taking the first recorded
    # a 5s preview of a 13s clip.
    new_filename = output_files[-1] if output_files else ""

    if not new_filename:
        raise RuntimeError(
            "Video generation completed without a recorded output."
        )

    def _update(s):
        s["clips"][clip_index]["video_filename"] = new_filename
        s["clips"][clip_index].pop("video_source_span", None)
        s["clips"][clip_index]["video_stale"] = False
        s["clips"][clip_index]["start_anchor_filename"] = (
            os.path.basename(start_path) if start_from_previous else None
        )
        s["clips"][clip_index]["end_anchor_filename"] = (
            os.path.basename(end_path) if end_on_next else None
        )
        s["clips"][clip_index]["_director_boundary_anchor_sources"] = (
            copy.deepcopy(boundary_anchor_sources)
        )
        s["clips"][clip_index]["tag"] = None
        s["clips"][clip_index].pop("approved_take_filename", None)
        s["clips"][clip_index].pop("approved_take_fingerprint", None)
        s["clips"][clip_index]["video_prompt"] = prompt
        s["clips"][clip_index]["_director_rendered_prompt"] = prompt
        s["clips"][clip_index]["_director_vocal_contract"] = (
            prompt_plan.get("_director_vocal_contract")
        )
        for key in (
            "_director_h3_source_prompt",
            "_director_h3_compiled_prompt",
            "_director_h3_prompt_mode",
            "_director_h3_model_family",
            "_director_speaker_registry",
            "_director_project_context",
            "_director_visual_style",
            "_director_opening_blocking",
            "_director_closing_blocking",
            "_director_audio_plan",
            "_director_audio_policy",
            "_director_dialogue_manifest_authoritative",
            "_director_source_contract",
            "_director_music_narrative",
            "_director_music_arc",
            "_director_source_event_ids",
            "_director_physical_state",
        ):
            if prompt_plan.get(key) is not None:
                s["clips"][clip_index][key] = prompt_plan.get(key)
        if new_filename not in s.get("output_files", []):
            s.setdefault("output_files", []).append(new_filename)
        s["video_execution_profile"] = execution_profile
        snapshot_params = s.get("_params_snapshot")
        if isinstance(snapshot_params, dict):
            snapshot_params["_director_video_execution_profile"] = (
                execution_profile
            )
            snapshot_video_params = snapshot_params.setdefault(
                "video_params", {}
            )
            snapshot_video_params["resolution"] = gen_params["resolution"]
        _mark_director_anchor_dependents_stale(
            s, clip_index, previous_source_snapshot, new_filename,
        )
    updated_state = _update_saved_pipeline(out_dir, pid, _update)
    if updated_state:
        _sync_live_pipeline_clip_state(pid, updated_state)

    return {"filename": new_filename, "clip_index": clip_index}


_DIRECTOR_SINGLE_ASSET_KEYS = (
    "audio_path",
    "audio_vocals_path",
    "reference_image_path",
    "voice_reference",
)
_DIRECTOR_LIST_ASSET_KEYS = (
    "character_ref_paths",
    "location_ref_paths",
    "prepared_clip_image_paths",
)


def _resolve_director_asset_path(value: object, out_dir: str) -> Optional[str]:
    """Resolve one submitted Director asset without accepting a directory.

    Browser uploads are normally relative to ``app/`` while restored projects
    can point into an output workspace.  A bounded basename search across the
    configured output root keeps v1 projects restorable after their workspace
    is no longer active, without treating an arbitrary user-provided path as a
    directory to copy.
    """

    if not isinstance(value, str) or not value.strip():
        return None
    raw = os.path.expanduser(value.strip())
    candidates = [
        raw,
        os.path.abspath(raw),
        os.path.join(os.getcwd(), raw),
        os.path.join(out_dir, raw),
    ]
    save_root = getattr(_wgp, "save_path", None)
    if save_root:
        candidates.append(os.path.join(str(save_root), raw))
    for candidate in candidates:
        try:
            resolved = os.path.realpath(candidate)
        except (OSError, TypeError, ValueError):
            continue
        if os.path.isfile(resolved):
            return resolved

    # Older pipeline JSON often retained only a workspace-relative filename.
    # Search the workspace folders under the output root (depth-limited);
    # avoid an unbounded walk through model folders or the rest of the
    # user's machine.
    basename = os.path.basename(raw.replace("\\", os.sep))
    roots = [out_dir]
    if save_root and os.path.realpath(str(save_root)) != os.path.realpath(out_dir):
        roots.append(str(save_root))
    for root in roots:
        if not os.path.isdir(root):
            continue
        direct = os.path.join(root, basename)
        if os.path.isfile(direct):
            return os.path.realpath(direct)
        for _workspace, child in _pipeline_search_dirs(root)[1:]:
            candidate = os.path.join(child, basename)
            if os.path.isfile(candidate):
                return os.path.realpath(candidate)
    return None


# ── Persistent Director project queue ────────────────────────────────────

def _director_queue_path(base_out_dir: str) -> str:
    return os.path.join(base_out_dir, _DIRECTOR_QUEUE_FILENAME)


def _write_director_queue_locked(base_out_dir: str, state: dict) -> None:
    os.makedirs(base_out_dir, exist_ok=True)
    _write_pipeline_json_unlocked(_director_queue_path(base_out_dir), state)


def _load_director_queue_locked(base_out_dir: str) -> dict:
    global _director_queue_state, _director_queue_base
    resolved_base = os.path.realpath(base_out_dir)
    if (
        _director_queue_state is not None
        and _director_queue_base == resolved_base
    ):
        return _director_queue_state

    state = {
        "version": _DIRECTOR_QUEUE_VERSION,
        "paused": True,
        "running": False,
        "entries": [],
    }
    path = _director_queue_path(resolved_base)
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                loaded = repair_payload(json.load(handle))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception as exc:
            print(f"[Director Queue] Could not load saved queue: {exc}")

    entries = state.get("entries")
    if not isinstance(entries, list):
        entries = []
    # A process restart cannot retain the parent worker.  Preserve the entry
    # but put it back in the held queue; the user can restart the batch without
    # losing its inputs or accidentally launching work during app startup.
    interrupted = False
    for entry in entries:
        if isinstance(entry, dict) and entry.get("status") == "running":
            entry["status"] = "held"
            entry["message"] = "Interrupted when Maestro stopped; ready to resume"
            entry["pipeline_id"] = None
            interrupted = True
    state["entries"] = entries
    state["paused"] = True
    state["running"] = False
    state["version"] = _DIRECTOR_QUEUE_VERSION
    _director_queue_state = state
    _director_queue_base = resolved_base
    if interrupted:
        _write_director_queue_locked(resolved_base, state)
    return state


def _public_director_queue_state(state: dict) -> dict:
    entries = []
    for raw in state.get("entries") or []:
        if not isinstance(raw, dict):
            continue
        entry = {key: copy.deepcopy(value) for key, value in raw.items() if key != "params"}
        params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
        entry.setdefault("scene_description", params.get("scene_description", ""))
        entry.setdefault("pipeline_type", params.get("pipeline_type", "music_video"))
        entry.setdefault("image_model", params.get("image_model", ""))
        entry.setdefault("video_model", params.get("video_model", ""))
        entries.append(entry)
    return {
        "version": state.get("version", _DIRECTOR_QUEUE_VERSION),
        "paused": bool(state.get("paused", True)),
        "running": bool(state.get("running", False)),
        "entries": entries,
    }


def list_director_queue(base_out_dir: str) -> dict:
    with _director_queue_lock:
        return _public_director_queue_state(
            _load_director_queue_locked(base_out_dir)
        )


def get_director_queue_entry(base_out_dir: str, entry_id: str) -> Optional[dict]:
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        for entry in state.get("entries") or []:
            if isinstance(entry, dict) and entry.get("id") == entry_id:
                return copy.deepcopy(entry)
    return None


def enqueue_director_pipeline(base_out_dir: str, params: dict) -> dict:
    """Freeze one complete Director request in the held render queue."""

    entry_id = uuid.uuid4().hex[:8]
    frozen = copy.deepcopy(params)
    frozen["auto_mode"] = True  # queued work must not wait for browser review
    frozen["_director_queue_entry_id"] = entry_id
    _materialize_director_assets(
        frozen,
        base_out_dir,
        entry_id,
        container="_director_queue_assets",
    )
    entry = {
        "id": entry_id,
        "status": "held",
        "message": "Ready",
        "created_at": time.time(),
        "started_at": None,
        "completed_at": None,
        "pipeline_id": None,
        "error": None,
        "params": frozen,
    }
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        state.setdefault("entries", []).append(entry)
        _write_director_queue_locked(base_out_dir, state)
        return _public_director_queue_state(state)


def update_director_queue_entry(
    base_out_dir: str,
    entry_id: str,
    params: dict,
) -> dict:
    """Replace a non-running held project with a newly frozen edit."""

    frozen = copy.deepcopy(params)
    frozen["auto_mode"] = True
    frozen["_director_queue_entry_id"] = entry_id
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        entry = next(
            (
                item for item in state.get("entries") or []
                if isinstance(item, dict) and item.get("id") == entry_id
            ),
            None,
        )
        if entry is None:
            raise ValueError("Director queue entry not found")
        if entry.get("status") == "running":
            raise PipelineBusyError(
                "The queued Director project has already started and cannot be edited."
            )
        # Reuse the entry-owned directory. Unchanged restored assets are
        # already there (copy_one safely no-ops for source == target), while
        # replacements receive deterministic names. Any superseded files stay
        # isolated inside this entry and are reclaimed when it is removed.
        _materialize_director_assets(
            frozen,
            base_out_dir,
            entry_id,
            container="_director_queue_assets",
        )
        should_run = bool(state.get("running") and not state.get("paused"))
        entry.update({
            "status": "queued" if should_run else "held",
            "message": "Queued" if should_run else "Ready (edited)",
            "updated_at": time.time(),
            "started_at": None,
            "completed_at": None,
            "pipeline_id": None,
            "error": None,
            "params": frozen,
        })
        _write_director_queue_locked(base_out_dir, state)
        return _public_director_queue_state(state)


def _set_director_queue_entry(
    base_out_dir: str,
    entry_id: str,
    **updates,
) -> Optional[dict]:
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        for entry in state.get("entries") or []:
            if isinstance(entry, dict) and entry.get("id") == entry_id:
                entry.update(updates)
                _write_director_queue_locked(base_out_dir, state)
                return copy.deepcopy(entry)
    return None


def _hold_director_queue_followups(base_out_dir: str, message: str) -> None:
    """Pause held follow-ups after a project does not complete successfully."""
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        state["paused"] = True
        for entry in state.get("entries") or []:
            if isinstance(entry, dict) and entry.get("status") == "queued":
                entry["status"] = "held"
                entry["message"] = message
        _write_director_queue_locked(base_out_dir, state)


def _run_director_queue(base_out_dir: str) -> None:
    global _director_queue_worker
    processed_statuses: list[str] = []
    try:
        while True:
            wait_for_active_pipeline = False
            with _director_queue_lock:
                state = _load_director_queue_locked(base_out_dir)
                if state.get("paused"):
                    state["running"] = False
                    _write_director_queue_locked(base_out_dir, state)
                    return
                entry = next(
                    (
                        item for item in state.get("entries") or []
                        if isinstance(item, dict)
                        and item.get("status") in {"held", "queued"}
                    ),
                    None,
                )
                if entry is None:
                    state["running"] = False
                    _write_director_queue_locked(base_out_dir, state)
                    return
                # A revision queued from an active Director render belongs
                # behind that render. Starting its planning worker immediately
                # can otherwise load a second local LLM beside the first run,
                # even though the generation-job GPU lock has not been reached
                # yet. Treat every live Director pipeline as the head of this
                # project queue, including a manual run started outside it.
                with _pipeline_lock:
                    active_pipeline = any(
                        str(item.get("status") or "").lower()
                        in _ACTIVE_PIPELINE_STATUSES
                        for item in _pipelines.values()
                        if isinstance(item, dict)
                    )
                if active_pipeline:
                    state["running"] = True
                    entry["message"] = "Waiting for the active Director project"
                    _write_director_queue_locked(base_out_dir, state)
                    wait_for_active_pipeline = True
                else:
                    entry["status"] = "running"
                    entry["message"] = "Starting Director project"
                    entry["started_at"] = time.time()
                    entry_id = str(entry["id"])
                    params = copy.deepcopy(entry.get("params") or {})
                    state["running"] = True
                    _write_director_queue_locked(base_out_dir, state)

            if wait_for_active_pipeline:
                time.sleep(1.0)
                continue

            try:
                params["_director_queue_entry_id"] = entry_id
                pid = start_pipeline(params)
                _set_director_queue_entry(
                    base_out_dir,
                    entry_id,
                    pipeline_id=pid,
                    message="Director project running",
                )
                last_queue_message = "Director project running"
                terminal = None
                while terminal is None:
                    current = get_pipeline(pid)
                    if current is None:
                        saved = load_pipeline_state(base_out_dir, pid)
                        current = saved or {}
                    status = str(current.get("status") or "").lower()
                    if status in _DIRECTOR_QUEUE_TERMINAL:
                        terminal = current
                        break
                    progress = current.get("progress") or {}
                    progress_message = str(
                        progress.get("message") or ""
                    ).strip()
                    if (
                        progress_message
                        and progress_message != last_queue_message
                    ):
                        _set_director_queue_entry(
                            base_out_dir,
                            entry_id,
                            message=progress_message,
                        )
                        last_queue_message = progress_message
                    time.sleep(1.0)
                status = str(terminal.get("status") or "failed").lower()
                _set_director_queue_entry(
                    base_out_dir,
                    entry_id,
                    status=status,
                    message=(
                        "Completed" if status == "completed"
                        else "Cancelled" if status == "cancelled"
                        else "Failed"
                    ),
                    error=terminal.get("error"),
                    completed_at=time.time(),
                )
                processed_statuses.append(status)
                if status != "completed":
                    _hold_director_queue_followups(
                        base_out_dir,
                        "Waiting for the previous project to be resumed",
                    )
            except Exception as exc:
                traceback.print_exc()
                _set_director_queue_entry(
                    base_out_dir,
                    entry_id,
                    status="failed",
                    message="Failed to start",
                    error=str(exc),
                    completed_at=time.time(),
                )
                processed_statuses.append("failed")
                _hold_director_queue_followups(
                    base_out_dir,
                    "Waiting for the previous project to be resumed",
                )
    finally:
        queue_terminal_event = None
        with _director_queue_lock:
            state = _load_director_queue_locked(base_out_dir)
            state["running"] = False
            _write_director_queue_locked(base_out_dir, state)
            if _director_queue_worker is threading.current_thread():
                _director_queue_worker = None
            pending = any(
                isinstance(item, dict)
                and item.get("status") in {"held", "queued", "running"}
                for item in state.get("entries") or []
            )
            if processed_statuses and not state.get("paused") and not pending:
                queue_terminal_event = {
                    "total": len(processed_statuses),
                    "completed": sum(
                        1 for status in processed_statuses
                        if status == "completed"
                    ),
                    "failed": sum(
                        1 for status in processed_statuses
                        if status == "failed"
                    ),
                    "cancelled": sum(
                        1 for status in processed_statuses
                        if status == "cancelled"
                    ),
                }
        if queue_terminal_event is not None and callable(_queue_terminal_callback):
            try:
                _queue_terminal_callback(queue_terminal_event)
            except Exception:
                pass


def start_director_queue(base_out_dir: str) -> dict:
    global _director_queue_worker
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        state["paused"] = False
        for entry in state.get("entries") or []:
            if isinstance(entry, dict) and entry.get("status") == "held":
                entry["status"] = "queued"
                entry["message"] = "Queued"
        state["running"] = any(
            isinstance(entry, dict) and entry.get("status") in {"queued", "running"}
            for entry in state.get("entries") or []
        )
        _write_director_queue_locked(base_out_dir, state)
        if state["running"] and (
            _director_queue_worker is None
            or not _director_queue_worker.is_alive()
        ):
            _director_queue_worker = threading.Thread(
                target=_run_director_queue,
                args=(base_out_dir,),
                daemon=False,
                name="maestro-director-queue",
            )
            _director_queue_worker.start()
        return _public_director_queue_state(state)


def pause_director_queue(base_out_dir: str) -> dict:
    """Stop dispatching after the currently running Director project."""

    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        state["paused"] = True
        for entry in state.get("entries") or []:
            if isinstance(entry, dict) and entry.get("status") == "queued":
                entry["status"] = "held"
                entry["message"] = "Ready"
        _write_director_queue_locked(base_out_dir, state)
        return _public_director_queue_state(state)


def remove_director_queue_entry(base_out_dir: str, entry_id: str, *, completed_only: bool = False) -> bool:
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        entries = state.get("entries") or []
        target = next(
            (entry for entry in entries if isinstance(entry, dict) and entry.get("id") == entry_id),
            None,
        )
        if target is None:
            return False
        if completed_only and target.get("status") != "completed":
            raise PipelineBusyError("This Director entry is no longer completed; its queue history was kept.")
        if target.get("status") == "running":
            raise PipelineBusyError(
                "The queued Director project is running; stop its pipeline first."
            )
        state["entries"] = [
            entry for entry in entries
            if not isinstance(entry, dict) or entry.get("id") != entry_id
        ]
        _write_director_queue_locked(base_out_dir, state)
    if completed_only:
        # Saved projects can still refer to these inputs. Clearing completed
        # history must not delete their media or queue-owned reference copies.
        return True
    asset_dir = os.path.realpath(
        os.path.join(base_out_dir, "_director_queue_assets", entry_id)
    )
    expected_root = os.path.realpath(
        os.path.join(base_out_dir, "_director_queue_assets")
    )
    try:
        if os.path.commonpath([asset_dir, expected_root]) == expected_root:
            shutil.rmtree(asset_dir, ignore_errors=True)
    except ValueError:
        pass
    return True


def reorder_director_queue(base_out_dir: str, entry_ids: list[str]) -> dict:
    with _director_queue_lock:
        state = _load_director_queue_locked(base_out_dir)
        entries = state.get("entries") or []
        by_id = {
            str(entry.get("id")): entry
            for entry in entries if isinstance(entry, dict)
        }
        requested = [by_id[item] for item in entry_ids if item in by_id]
        remainder = [entry for entry in entries if entry not in requested]
        running = [entry for entry in entries if isinstance(entry, dict) and entry.get("status") == "running"]
        state["entries"] = running + [entry for entry in requested if entry not in running] + [entry for entry in remainder if entry not in running]
        _write_director_queue_locked(base_out_dir, state)
        return _public_director_queue_state(state)


def _director_asset_filename(key: str, index: Optional[int], source: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("._") or "asset"
    suffix = f"_{index + 1}" if index is not None else ""
    original = re.sub(
        r"[^A-Za-z0-9_.-]+", "_", os.path.basename(source)
    ).strip("._") or "file"
    return f"{stem}{suffix}_{original}"


def _materialize_director_assets(
    params: dict,
    out_dir: str,
    owner_id: str,
    *,
    container: str = "_director_assets",
) -> dict:
    """Copy input media into durable project-owned storage.

    The saved JSON is only a dependable project file if its references do not
    point at browser upload scratch space.  This function rewrites submitted
    paths to owned absolute files and records a UI-safe relative path for each
    one.  Missing legacy inputs are left untouched so the caller can surface a
    precise validation error rather than silently dropping a reference.
    """

    asset_dir = os.path.join(out_dir, container, owner_id)
    manifest: dict[str, object] = {}

    def copy_one(key: str, value: object, index: Optional[int] = None):
        source = _resolve_director_asset_path(value, out_dir)
        if not source:
            return value, None
        os.makedirs(asset_dir, exist_ok=True)
        filename = _director_asset_filename(key, index, source)
        target = os.path.join(asset_dir, filename)
        source_real = os.path.realpath(source)
        target_real = os.path.realpath(target)
        if source_real != target_real:
            shutil.copy2(source_real, target_real)
        serve_path = os.path.relpath(target_real, out_dir).replace(os.sep, "/")
        return target_real, {
            "path": target_real,
            "serve_path": serve_path,
            "original_name": os.path.basename(source_real),
        }

    for key in _DIRECTOR_SINGLE_ASSET_KEYS:
        if not params.get(key):
            continue
        rewritten, item = copy_one(key, params.get(key))
        params[key] = rewritten
        if item:
            manifest[key] = item

    for key in _DIRECTOR_LIST_ASSET_KEYS:
        values = params.get(key)
        if not isinstance(values, list):
            continue
        rewritten_values = []
        manifest_values = []
        for index, value in enumerate(values):
            rewritten, item = copy_one(key, value, index)
            rewritten_values.append(rewritten)
            manifest_values.append(item)
        params[key] = rewritten_values
        if any(item is not None for item in manifest_values):
            manifest[key] = manifest_values

    omni_references = params.get("minimax_h3_references")
    if isinstance(omni_references, list):
        rewritten_references: list[object] = []
        manifest_references: list[object] = []
        for index, raw in enumerate(omni_references):
            if not isinstance(raw, dict):
                rewritten_references.append(raw)
                manifest_references.append(None)
                continue
            reference = dict(raw)
            reference_manifest: dict[str, object] = {}
            rewritten, item = copy_one(
                "minimax_h3_references", reference.get("path"), index
            )
            reference["path"] = rewritten
            if item:
                reference_manifest["path"] = item

            attached_audio = reference.get("audio_path")
            if attached_audio:
                rewritten_audio, audio_item = copy_one(
                    "minimax_h3_reference_audio", attached_audio, index
                )
                reference["audio_path"] = rewritten_audio
                if audio_item:
                    reference_manifest["audio_path"] = audio_item

            rewritten_references.append(reference)
            manifest_references.append(reference_manifest or None)

        params["minimax_h3_references"] = rewritten_references
        if any(item is not None for item in manifest_references):
            manifest["minimax_h3_references"] = manifest_references

    params["_director_asset_manifest"] = manifest
    return manifest


@_exclusive_pipeline_operation
def rejoin_clips(out_dir: str, pid: str) -> dict:
    return _rejoin_clips_impl(out_dir, pid)


def _saved_music_rejoin_options(
    state: dict,
    clips: list[dict],
    audio_path: Optional[str],
) -> dict:
    """Return exact frame bounds only for a complete saved Music timeline.

    Older projects and Story timelines do not have the explicit per-clip
    output-frame contract. Keep their historical concat behavior instead of
    inferring a target from rounded seconds or generated clip metadata.
    """
    if not isinstance(state, dict) or state.get("pipeline_type") != "music_video":
        return {}
    if not isinstance(clips, list) or len(clips) < 2:
        return {}

    planned_clips = []
    for clip in clips:
        if not isinstance(clip, dict):
            return {}
        planned = clip.get("planned_clip")
        if (
            not isinstance(planned, dict)
            or isinstance(planned.get("music_timing_version"), bool)
            or planned.get("music_timing_version") != 1
        ):
            return {}
        for key in ("start", "end"):
            value = planned.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return {}
            if not math.isfinite(float(value)):
                return {}
        if float(planned["end"]) <= float(planned["start"]):
            return {}
        planned_clips.append(planned)

    # A frame-bounded rejoin is safe only when the persisted soundtrack
    # windows still form one exact, ordered timeline. Do not silently bridge a
    # gap or overlap in an incomplete/legacy plan.
    if any(
        abs(float(left["end"]) - float(right["start"])) > 1e-6
        for left, right in zip(planned_clips, planned_clips[1:])
    ):
        return {}

    try:
        total_frames = music_output_frame_total(
            [planned.get("output_frames") for planned in planned_clips]
        )
    except (TypeError, ValueError):
        return {}
    if total_frames <= 0:
        return {}

    snapshot = state.get("_params_snapshot") or {}
    profile = state.get("video_execution_profile")
    profile = profile if isinstance(profile, dict) else {}
    snapshot_profile = snapshot.get("_director_video_execution_profile")
    snapshot_profile = snapshot_profile if isinstance(snapshot_profile, dict) else {}

    def _valid_fps(value):
        if isinstance(value, bool):
            return None
        try:
            candidate = float(value)
        except (TypeError, ValueError):
            return None
        return candidate if math.isfinite(candidate) and candidate > 0 else None

    fps = _valid_fps(profile.get("fps"))
    if fps is None:
        fps = _valid_fps(snapshot_profile.get("fps"))
    if fps is None:
        # Old saved profiles can lack fps. Resolve it from the same model
        # catalog used by Director generation; never guess from rounded clip
        # durations or a frontend default.
        video_model = (
            state.get("video_model")
            or snapshot.get("video_model")
            or profile.get("model_type")
            or snapshot_profile.get("model_type")
        )
        getter = getattr(_wgp, "get_model_def", None)
        if video_model and callable(getter):
            try:
                model_def = getter(video_model) or {}
            except Exception:
                model_def = {}
            if isinstance(model_def, dict):
                fps = _valid_fps(model_def.get("fps"))
    if fps is None:
        return {}

    duration_sec = total_frames / fps
    options = {"video_duration_sec": duration_sec}
    if audio_path:
        options.update({
            "pad_audio": True,
            "audio_duration_sec": duration_sec,
            "max_audio_pad_sec": 1.0 / fps,
        })
    return options


def _rejoin_clips_impl(out_dir: str, pid: str) -> dict:
    """Re-join all clips from a saved pipeline using current best versions. Returns {filename}."""
    state = load_pipeline_state(out_dir, pid)
    if not state:
        raise ValueError(f"Pipeline {pid} not found")

    pipeline_file = _find_pipeline_file(out_dir, pid)
    clip_out_dir = os.path.dirname(pipeline_file) if pipeline_file else out_dir

    clips = state.get("clips", [])
    stale_clip_numbers = [
        str(index + 1)
        for index, clip in enumerate(clips)
        if clip.get("video_stale")
    ]
    if stale_clip_numbers:
        raise ValueError(
            "Regenerate stale video clip(s) "
            f"{', '.join(stale_clip_numbers)} before rejoining."
        )

    if shot_images_required(_saved_pipeline_shot_image_policy(state)):
        invalid_start_numbers = _invalid_saved_media_numbers(
            [clip.get("start_image_filename") for clip in clips],
            len(clips),
            clip_out_dir,
            "image",
        )
        if invalid_start_numbers:
            invalid_labels = ", ".join(
                str(index) for index in invalid_start_numbers
            )
            raise ValueError(
                "Regenerate missing or invalid start image(s) for clip(s) "
                f"{invalid_labels} before rejoining."
            )

    invalid_video_numbers = _invalid_saved_media_numbers(
        [clip.get("video_filename") for clip in clips],
        len(clips),
        clip_out_dir,
        "video",
    )
    if invalid_video_numbers:
        invalid_labels = ", ".join(
            str(index) for index in invalid_video_numbers
        )
        raise ValueError(
            "Regenerate missing or invalid video clip(s) "
            f"{invalid_labels} before rejoining."
        )

    video_files = [
        os.path.join(clip_out_dir, clip["video_filename"])
        for clip in clips
    ]

    if len(video_files) < 2:
        raise ValueError(f"Need at least 2 video clips to rejoin, found {len(video_files)}")

    # Lay the pristine source song over the rejoined video, exactly like the
    # original pipeline's multiclip join does — per-clip embedded audio is a
    # windowed generation, the full track is the real soundtrack. Story-mode
    # pipelines (no song) concat with the clips' own audio.
    snapshot = state.get("_params_snapshot") or {}
    pipeline_type = str(
        state.get("pipeline_type") or snapshot.get("pipeline_type") or "music_video"
    )
    advisory_cards = snapshot.get("_director_title_cards_advisory") is True
    seamless = bool(state.get("seamless", snapshot.get("seamless", True)))
    source_audio_attached = bool(snapshot.get("audio_path"))
    saved_resolved_cards = snapshot.get("_director_title_cards_resolved")
    if not isinstance(saved_resolved_cards, list):
        saved_resolved_cards = None
    if saved_resolved_cards is not None:
        title_cards = normalize_director_title_cards(
            saved_resolved_cards,
            clip_count=len(clips),
            advisory=advisory_cards,
            pipeline_type=pipeline_type,
            has_source_audio=source_audio_attached,
            seamless=seamless,
        )
    else:
        raw_title_cards = snapshot.get("title_cards")
        if raw_title_cards is None:
            raw_title_cards = state.get("title_cards")
        try:
            source_clip_count = int(
                snapshot.get("_director_title_card_source_clip_count")
                or len(clips)
            )
        except (TypeError, ValueError, OverflowError):
            source_clip_count = len(clips)
        title_cards = normalize_director_title_cards(
            raw_title_cards,
            clip_count=source_clip_count,
            advisory=advisory_cards,
            pipeline_type=pipeline_type,
            has_source_audio=source_audio_attached,
            seamless=seamless,
        )
        if title_cards:
            title_cards = _resolve_director_title_card_anchors(
                title_cards,
                source_clip_count=source_clip_count,
                clip_plans=[{} for _clip in clips],
                planned_clips=[
                    clip.get("planned_clip") or {} for clip in clips
                ],
                advisory=advisory_cards,
            )
            title_cards = normalize_director_title_cards(
                title_cards,
                clip_count=len(clips),
                advisory=advisory_cards,
                pipeline_type=pipeline_type,
                has_source_audio=source_audio_attached,
                seamless=seamless,
            )
    audio_path = snapshot.get("audio_path") or None
    if audio_path and not os.path.isfile(audio_path):
        audio_path = None
    audio_start_sec = _audio_timeline_start([
        clip.get("planned_clip") or {} for clip in clips
    ]) if audio_path else 0.0
    join_options = _saved_music_rejoin_options(state, clips, audio_path)

    import time as _time
    timestamp = _time.strftime("%Y-%m-%d-%Hh%Mm%Ss")
    output_config = getattr(_wgp, "server_config", {}) or {}
    encoding = get_video_encoding(
        output_config.get("video_output_codec", "libx264_8"),
        output_config.get("video_container", "mp4"),
    )
    extension = encoding["extension"]
    output_name = f"{timestamp}_rejoin_multiclip{extension}"
    output_path = os.path.join(clip_out_dir, output_name)
    while os.path.exists(output_path):
        output_name = f"{timestamp}_{uuid.uuid4().hex[:8]}_rejoin_multiclip{extension}"
        output_path = os.path.join(clip_out_dir, output_name)

    try:
        rendered_cards = _director_render_title_cards(
            title_cards,
            out_dir=clip_out_dir,
            pid=pid,
            params=snapshot,
        ) if title_cards else []
        intertitles = [
            card for card in title_cards if card.get("role") == "intertitle"
        ]
        if intertitles:
            ordered = _interleave_director_title_cards(
                video_files, title_cards, rendered_cards,
            )
            preserve_audio = any(
                _director_video_has_audio(path) for path in video_files
            )
            _director_join_title_card_segments(
                ordered,
                output_path,
                preserve_embedded_audio=preserve_audio,
                cache_dir=os.path.dirname(rendered_cards[0]["asset_path"]),
            )
        else:
            # concatenate_multi_clip_videos is the join the original pipeline
            # uses (ffmpeg concat FILTER, re-encodes to a uniform format).
            ok = _wgp.concatenate_multi_clip_videos(
                video_files,
                output_path,
                audio_path,
                audio_start_sec=audio_start_sec,
                codec_type=encoding["codec_type"],
                container=encoding["container"],
                **join_options,
            )
            if not ok or not os.path.isfile(output_path):
                raise RuntimeError("ffmpeg concatenation failed (see server log for the clip that broke it)")

        title_card_source_files = list(video_files)
        edge_cards = [
            (card, rendered)
            for card, rendered in zip(title_cards, rendered_cards)
            if card.get("role") in {"opening", "end"}
        ]
        opening_paths = [
            rendered["asset_path"]
            for card, rendered in edge_cards
            if card.get("role") == "opening"
        ]
        end_paths = [
            rendered["asset_path"]
            for card, rendered in edge_cards
            if card.get("role") == "end"
        ]
        if opening_paths or end_paths:
            base_has_audio = _director_video_has_audio(output_path)
            cache_dir = (
                os.path.dirname(rendered_cards[0]["asset_path"])
                if rendered_cards else os.path.join(clip_out_dir, "_director_title_cards", str(pid))
            )
            if not base_has_audio:
                ffmpeg, _ffprobe = _director_media_tools()
                opening_paths = [
                    _director_title_card_video_only(
                        path, cache_dir=cache_dir, ffmpeg=ffmpeg,
                    )
                    for path in opening_paths
                ]
                end_paths = [
                    _director_title_card_video_only(
                        path, cache_dir=cache_dir, ffmpeg=ffmpeg,
                    )
                    for path in end_paths
                ]
            wrapped_path = _director_title_card_join_path(
                output_path,
                out_dir=clip_out_dir,
                multiclip=True,
            )
            _director_join_title_card_segments(
                [*opening_paths, output_path, *end_paths],
                wrapped_path,
                preserve_embedded_audio=base_has_audio,
                cache_dir=cache_dir,
            )
            title_card_source_files.extend([*opening_paths, *end_paths])
            output_path = wrapped_path
            output_name = os.path.basename(output_path)

        if not os.path.isfile(output_path) or os.path.getsize(output_path) <= 0:
            raise RuntimeError("ffmpeg concatenation failed (see server log for the clip that broke it)")
        print(f"[Pipeline] Rejoined {len(video_files)} clips -> {output_name}")

        # A rejoined master must retain Director ownership, just like the
        # original output, for gallery grouping and full-project restoration.
        # Keep the original masters and their metadata intact.
        if title_cards:
            _write_director_title_card_manifest(
                output_path,
                pid=pid,
                params=snapshot,
                cards=title_cards,
                source_files=title_card_source_files,
            )
        else:
            with _pipeline_file_lock:
                _write_pipeline_json_unlocked(
                    os.path.splitext(output_path)[0] + ".meta.json",
                    {
                        "params": {
                            "_director_pipeline_id": pid,
                            "video_quality": encoding["codec_type"],
                            "video_container": encoding["container"],
                        },
                        "director_pipeline_id": pid,
                        "director_artifact_kind": "joined",
                        "generation_mode": "video",
                        "created_at": _time.time(),
                        "output_filename": output_name,
                        "director_source_clips": [clip["video_filename"] for clip in clips],
                    },
                )

        # Update pipeline state
        def _update(s):
            if output_name not in s.get("output_files", []):
                s.setdefault("output_files", []).append(output_name)
        _update_saved_pipeline(out_dir, pid, _update)

        return {"filename": output_name}
    except Exception as e:
        raise RuntimeError(f"Rejoin failed: {e}")


def _plan_pipeline_repair(out_dir: str, pid: str, state: dict) -> dict:
    """Build a deterministic repair plan from recorded files on disk."""
    pipeline_file = _find_pipeline_file(out_dir, pid)
    if not pipeline_file:
        raise ValueError(f"Pipeline {pid} not found")
    clip_out_dir = os.path.dirname(pipeline_file)
    clips = state.get("clips") or []

    requires_shot_images = shot_images_required(
        _saved_pipeline_shot_image_policy(state)
    )
    invalid_images = (
        {
            number - 1
            for number in _invalid_saved_media_numbers(
                [clip.get("start_image_filename") for clip in clips],
                len(clips),
                clip_out_dir,
                "image",
            )
        }
        if requires_shot_images
        else set()
    )
    invalid_videos = {
        number - 1
        for number in _invalid_saved_media_numbers(
            [clip.get("video_filename") for clip in clips],
            len(clips),
            clip_out_dir,
            "video",
        )
    }
    image_indices = sorted(invalid_images)
    video_indices = sorted(
        invalid_videos
        | invalid_images
        | {
            index
            for index, clip in enumerate(clips)
            if clip.get("video_stale")
        }
    )

    missing_image_prompts = [
        index + 1 for index in image_indices
        if not str(clips[index].get("image_prompt") or "").strip()
    ]
    if missing_image_prompts:
        labels = ", ".join(str(index) for index in missing_image_prompts)
        raise ValueError(
            f"Missing image prompt for repair clip(s) {labels}."
        )
    missing_video_prompts = [
        index + 1 for index in video_indices
        if not str(clips[index].get("video_prompt") or "").strip()
    ]
    if missing_video_prompts:
        labels = ", ".join(str(index) for index in missing_video_prompts)
        raise ValueError(
            f"Missing video prompt for repair clip(s) {labels}."
        )

    should_rejoin = len(clips) >= 2
    return {
        "image_indices": image_indices,
        "video_indices": video_indices,
        "should_rejoin": should_rejoin,
        "clip_count": len(clips),
        "total": (
            len(image_indices)
            + len(video_indices)
            + (1 if should_rejoin else 0)
        ),
    }


def _repair_queue_message(plan: dict) -> str:
    parts = []
    image_count = len(plan["image_indices"])
    video_count = len(plan["video_indices"])
    if image_count:
        parts.append(f"{image_count} image{'s' if image_count != 1 else ''}")
    if video_count:
        parts.append(f"{video_count} video{'s' if video_count != 1 else ''}")
    if plan["should_rejoin"]:
        parts.append("final join")
    return "Queued " + (", ".join(parts) if parts else "repair check")


def _persist_repair_state_unlocked(
    out_dir: str,
    pid: str,
    control: dict,
    *,
    replace: bool = False,
    **updates,
) -> Optional[dict]:
    """Persist repair status while the caller holds control['state_lock']."""
    operation_id = control["operation_id"]
    now = time.time()

    def _update(state):
        existing = state.get("repair")
        if (
            not replace
            and isinstance(existing, dict)
            and existing.get("operation_id") != operation_id
        ):
            return
        repair = {} if replace else dict(existing or {})
        repair.update(updates)
        repair["operation_id"] = operation_id
        repair["updated_at"] = now
        state["repair"] = repair

    saved = _update_saved_pipeline(out_dir, pid, _update)
    repair = (saved or {}).get("repair")
    if not isinstance(repair, dict) or repair.get("operation_id") != operation_id:
        return None
    snapshot = dict(repair)
    with _pipeline_lock:
        current = _pipeline_repairs.get(pid)
        if current is control:
            current["snapshot"] = snapshot
    return snapshot


def _persist_repair_state(
    out_dir: str,
    pid: str,
    control: dict,
    *,
    replace: bool = False,
    **updates,
) -> Optional[dict]:
    with control["state_lock"]:
        return _persist_repair_state_unlocked(
            out_dir, pid, control, replace=replace, **updates,
        )


def _raise_if_repair_cancelled(control: dict) -> None:
    if control["cancel_event"].is_set():
        raise _RepairCancelledError("Repair cancelled")


def _finish_pipeline_repair(
    out_dir: str,
    pid: str,
    control: dict,
    *,
    status: str,
    phase: str,
    current: int,
    total: int,
    message: str,
    error: Optional[str] = None,
    result_filename: Optional[str] = None,
) -> Optional[dict]:
    with control["state_lock"]:
        # Decide completion-versus-cancellation while holding the same lock
        # used by cancel_pipeline_repair. Whichever path enters first wins:
        # completion marks the control as finishing, while cancellation sets
        # the absorbing event before a terminal snapshot can be chosen.
        with _pipeline_lock:
            current_control = _pipeline_repairs.get(pid)
            if current_control is control:
                current_control["finishing"] = True
            cancel_requested = control["cancel_event"].is_set()
        if status == "completed" and cancel_requested:
            status = "cancelled"
            phase = "cancelled"
            message = "Repair cancelled"
            error = None
        return _persist_repair_state_unlocked(
            out_dir,
            pid,
            control,
            status=status,
            phase=phase,
            current=current,
            total=total,
            clip_index=None,
            message=message,
            error=error,
            cancel_requested=cancel_requested,
            completed_at=time.time(),
            result_filename=result_filename,
        )


def _run_pipeline_repair(
    out_dir: str,
    pid: str,
    control: dict,
    plan: dict,
) -> None:
    """Run one full Dashboard repair independently of the browser."""
    current = 0
    total = plan["total"]
    clip_count = plan["clip_count"]
    result_filename = None
    try:
        _raise_if_repair_cancelled(control)
        _persist_repair_state(
            out_dir,
            pid,
            control,
            status="running",
            phase="images" if plan["image_indices"] else "videos",
            current=current,
            total=total,
            clip_index=None,
            message="Starting repair",
            error=None,
        )

        for clip_index in plan["image_indices"]:
            _raise_if_repair_cancelled(control)
            _persist_repair_state(
                out_dir,
                pid,
                control,
                status="running",
                phase="images",
                current=current,
                total=total,
                clip_index=clip_index,
                message=f"Generating start image for clip {clip_index + 1} of {clip_count}",
                error=None,
            )
            _rerun_clip_image_impl(out_dir, pid, clip_index)
            _raise_if_repair_cancelled(control)
            current += 1
            _persist_repair_state(
                out_dir,
                pid,
                control,
                status="running",
                phase="images",
                current=current,
                total=total,
                clip_index=clip_index,
                message=f"Finished start image for clip {clip_index + 1}",
                error=None,
            )

        for clip_index in plan["video_indices"]:
            _raise_if_repair_cancelled(control)
            _persist_repair_state(
                out_dir,
                pid,
                control,
                status="running",
                phase="videos",
                current=current,
                total=total,
                clip_index=clip_index,
                message=f"Generating video for clip {clip_index + 1} of {clip_count}",
                error=None,
            )
            _rerun_clip_video_impl(out_dir, pid, clip_index)
            _raise_if_repair_cancelled(control)
            current += 1
            _persist_repair_state(
                out_dir,
                pid,
                control,
                status="running",
                phase="videos",
                current=current,
                total=total,
                clip_index=clip_index,
                message=f"Finished video for clip {clip_index + 1}",
                error=None,
            )

        if plan["should_rejoin"]:
            _raise_if_repair_cancelled(control)
            _persist_repair_state(
                out_dir,
                pid,
                control,
                status="running",
                phase="rejoin",
                current=current,
                total=total,
                clip_index=None,
                message=f"Joining {clip_count} repaired clips",
                error=None,
            )
            result = _rejoin_clips_impl(out_dir, pid)
            result_filename = result.get("filename")
            _raise_if_repair_cancelled(control)
            current += 1

        _finish_pipeline_repair(
            out_dir,
            pid,
            control,
            status="completed",
            phase="completed",
            current=current,
            total=total,
            message=(
                "Repair complete and clips joined"
                if plan["should_rejoin"]
                else "Repair complete"
            ),
            result_filename=result_filename,
        )
    except (GenerationCancelledError, _RepairCancelledError):
        _finish_pipeline_repair(
            out_dir,
            pid,
            control,
            status="cancelled",
            phase="cancelled",
            current=current,
            total=total,
            message="Repair cancelled",
        )
    except Exception as exc:
        print(f"[Pipeline {pid}] Repair failed: {exc}")
        traceback.print_exc()
        _finish_pipeline_repair(
            out_dir,
            pid,
            control,
            status="failed",
            phase="failed",
            current=current,
            total=total,
            message="Repair stopped after an error",
            error=str(exc),
        )
    finally:
        with _pipeline_lock:
            if _pipeline_repairs.get(pid) is control:
                _pipeline_repairs.pop(pid, None)
        _release_pipeline_operation(pid)


def _run_pipeline_repair_after_ready(
    out_dir: str,
    pid: str,
    control: dict,
    plan: dict,
) -> None:
    """Keep even a zero-unit worker alive until start publication finishes."""
    ready_event = control.get("ready_event")
    if ready_event is not None:
        ready_event.wait()
    # The starter owns cleanup when publication itself failed. In the rare
    # case a Thread implementation began running before start() raised, do
    # not let that worker execute a repair after the failed reservation.
    if control.get("start_error") is not None:
        return
    _run_pipeline_repair(out_dir, pid, control, plan)


def _repair_start_result(pid: str, control: dict) -> dict:
    """Wait for an atomic start reservation to publish its first snapshot."""
    ready_event = control.get("ready_event")
    if ready_event is not None:
        ready_event.wait()
    start_error = control.get("start_error")
    if start_error is not None:
        raise start_error
    return {
        "pipeline_id": pid,
        "repair": dict(control.get("snapshot") or {}),
    }


def start_pipeline_repair(out_dir: str, pid: str) -> dict:
    """Start or reconnect to a server-owned repair batch."""
    with _pipeline_lock:
        existing = _pipeline_repairs.get(pid)
        if existing is not None:
            control = existing
            starter = False
        else:
            # Claim the operation and publish a reservation in one critical
            # section. A simultaneous duplicate now waits for this starter's
            # persisted snapshot instead of falling into the claim gap and
            # receiving a spurious busy response.
            if not _claim_pipeline_operation_locked(pid):
                raise PipelineBusyError(
                    "Pipeline is still active; try again shortly."
                )
            operation_id = uuid.uuid4().hex[:12]
            control = {
                "operation_id": operation_id,
                "snapshot": {},
                "cancel_event": threading.Event(),
                "state_lock": threading.Lock(),
                "finishing": False,
                "thread": None,
                "ready_event": threading.Event(),
                "start_error": None,
            }
            _pipeline_repairs[pid] = control
            starter = True

    if not starter:
        return _repair_start_result(pid, control)

    try:
        state = load_pipeline_state(out_dir, pid)
        if not state:
            raise ValueError(f"Pipeline {pid} not found")
        plan = _plan_pipeline_repair(out_dir, pid, state)
        required_stages = tuple(
            stage
            for stage, indices in (
                ("image", plan["image_indices"]),
                ("video", plan["video_indices"]),
            )
            if indices
        )
        if required_stages:
            _validate_director_models(
                _director_params_from_saved_state(state),
                stages=required_stages,
            )
        started_at = time.time()
        initial = {
            "operation_id": control["operation_id"],
            "status": "queued",
            "phase": "queued",
            "current": 0,
            "total": plan["total"],
            "clip_index": None,
            "message": _repair_queue_message(plan),
            "error": None,
            "cancel_requested": False,
            "started_at": started_at,
            "updated_at": started_at,
            "completed_at": None,
            "result_filename": None,
        }
        with _pipeline_lock:
            if _pipeline_repairs.get(pid) is control:
                control["snapshot"] = dict(initial)

        persisted = _persist_repair_state(
            out_dir, pid, control, replace=True, **initial,
        )
        if not persisted:
            raise RuntimeError("Could not persist repair status")

        thread = threading.Thread(
            target=_run_pipeline_repair_after_ready,
            args=(out_dir, pid, control, plan),
            daemon=False,
            name=f"director-repair-{pid}",
        )
        with _pipeline_lock:
            control["thread"] = thread
        thread.start()
        control["ready_event"].set()
        return {"pipeline_id": pid, "repair": persisted}
    except BaseException as exc:
        try:
            _finish_pipeline_repair(
                out_dir,
                pid,
                control,
                status="failed",
                phase="failed",
                current=0,
                total=(control.get("snapshot") or {}).get("total", 0),
                message="Could not start repair",
                error=str(exc),
            )
        except Exception:
            traceback.print_exc()
        with _pipeline_lock:
            control["start_error"] = exc
            if _pipeline_repairs.get(pid) is control:
                _pipeline_repairs.pop(pid, None)
        control["ready_event"].set()
        _release_pipeline_operation(pid)
        raise


def cancel_pipeline_repair(out_dir: str, pid: str) -> Optional[dict]:
    """Request cancellation and abort the repair's in-flight child job."""
    with _pipeline_lock:
        control = _pipeline_repairs.get(pid)
        if not control:
            return None

    # A newly reserved repair has not persisted its operation snapshot yet.
    # Wait outside both locks so the starter can publish (or fail), then
    # revalidate the exact control below. The worker uses the same gate, so
    # cancel never acts on an old/no repair record during this handshake.
    ready_event = control.get("ready_event")
    if ready_event is not None:
        ready_event.wait()

    with control["state_lock"]:
        with _pipeline_lock:
            current = _pipeline_repairs.get(pid)
            if current is not control or current.get("finishing"):
                return dict(control.get("snapshot") or {})
            control["cancel_event"].set()
            # Keep the registry lock through job selection and abort. Without
            # this boundary the old repair could tear down, a successor could
            # register the same pid, and this late abort would cancel the
            # successor's child job instead.
            _abort_pipeline_jobs(pid)
        snapshot = _persist_repair_state_unlocked(
            out_dir,
            pid,
            control,
            status="cancelling",
            message="Cancelling repair after the current model step",
            cancel_requested=True,
        )
    return snapshot


def init(
    jobs_dict,
    run_gen_fn,
    wgp_module,
    gen_lock=None,
    active_gen_states=None,
    terminal_callback=None,
    queue_terminal_callback=None,
    prepare_generation_engine=None,
):
    """Called by launch.py to wire up shared references."""
    global _jobs, _run_generation, _wgp, _gen_lock, _active_gen_states
    global _terminal_callback, _queue_terminal_callback, _prepare_generation_engine
    _jobs = jobs_dict
    _run_generation = run_gen_fn
    _wgp = wgp_module
    _gen_lock = gen_lock
    _active_gen_states = active_gen_states
    _terminal_callback = terminal_callback
    _queue_terminal_callback = queue_terminal_callback
    _prepare_generation_engine = prepare_generation_engine


class _DirectorOutputs(list):
    """List-compatible outputs that retain exact Director clip ownership."""

    def __init__(self, values, clip_output_files=None):
        super().__init__(values)
        self.clip_output_files = dict(clip_output_files or {})


class _GenerationFailedError(RuntimeError):
    """A failed Director video job may still have completed shot files."""

    def __init__(self, message: str, output_files: _DirectorOutputs):
        super().__init__(message)
        self.output_files = output_files


class _GenerationTimeoutError(RuntimeError):
    def __init__(self, output_files: _DirectorOutputs):
        super().__init__("Generation timed out")
        self.output_files = output_files


class GenerationCancelledError(RuntimeError):
    """A detached Dashboard generation was cancelled after settling."""

    def __init__(self, output_files: _DirectorOutputs):
        super().__init__("Re-run cancelled")
        self.output_files = output_files


def _director_job_outputs(job: dict) -> _DirectorOutputs:
    """Collapse multi-window files to the final output for each clip."""
    snapshot = snapshot_job(job)
    output_files = list(snapshot.get("output_files") or [])
    clip_outputs = snapshot.get("clip_output_files") or {}
    if not isinstance(clip_outputs, dict) or not clip_outputs:
        return _DirectorOutputs(output_files)

    indexed = []
    for index, filename in clip_outputs.items():
        try:
            indexed.append((int(index), filename))
        except (TypeError, ValueError):
            continue
    indexed.sort(key=lambda item: item[0])
    collapsed = [filename for _, filename in indexed if filename]
    join_output = snapshot.get("join_output_file")
    if join_output and join_output not in collapsed:
        collapsed.append(join_output)
    return _DirectorOutputs(
        collapsed or output_files,
        {index: filename for index, filename in indexed if filename},
    )


def _submit_and_wait(
    params: dict,
    timeout_s: float = 600,
    workspace: str = None,
    out_dir: str = None,
    job_id: str = None,
) -> list[str]:
    """Submit a generation job and block until it completes.

    ``timeout_s`` is a no-progress timeout, not a total batch-duration cap.
    Long Director batches can legitimately take many hours while continuing
    to finish clips. Raises only when the job fails, is cancelled, or makes no
    observable progress for the complete timeout interval.
    """
    _prepare_director_generation_params(params)
    # Most Director child jobs can use an internal random id. A caller that
    # has to follow a blocking request from the browser (Director's generated
    # soundtrack flow) may reserve the id up front so the UI can poll the
    # ordinary /status endpoint while this waiter is still running.
    job_id = str(job_id or uuid.uuid4().hex[:8]).strip()
    if not job_id:
        raise ValueError("Generation job id cannot be empty")
    if job_id in _jobs:
        raise RuntimeError(f"Generation job id already exists: {job_id}")
    job = {
        "id": job_id,
        "status": "queued",
        "progress": 0,
        "step": 0,
        "total_steps": 0,
        "phase": "",
        "message": "Queued",
        "created_at": time.time(),
        "params": params,
        "output_files": [],
        "error": None,
        "workspace": workspace,
        "out_dir": out_dir,
    }
    if _prepare_generation_engine is not None:
        # Freeze route selection before registering or starting this child.
        # The callback only captures the engine choice; ComfyUI receipts and
        # prompt submission remain owned by launch.py's normal worker path.
        job["generation_engine_snapshot"] = _prepare_generation_engine(params)
    _dir_pid = params.get("_director_pipeline_id")
    _detached_operation = bool(params.get("_director_detached_operation"))
    _repair_operation_id = params.get("_director_repair_operation_id")
    _skip_generation = False

    def _run_tracked_generation() -> None:
        try:
            # A repair cancellation may win before this newly published
            # child thread begins executing. Do not invoke generation for a
            # detached repair child that registration already made terminal.
            # Ordinary pipeline cancellation still enters _run_generation so
            # its existing settle path can publish already-produced outputs.
            if _skip_generation:
                return
            _run_generation(job_id)
        finally:
            if _dir_pid:
                with _pipeline_lock:
                    child_jobs = _pipeline_child_jobs.get(_dir_pid)
                    if child_jobs is not None:
                        child_jobs.discard(job_id)
                        if not child_jobs:
                            _pipeline_child_jobs.pop(_dir_pid, None)

    # Run generation in a separate thread (it acquires _gen_lock internally).
    # The child lease outlives this waiter if cancellation cannot settle
    # promptly, keeping destructive Dashboard actions away from a live writer.
    # Non-daemon so the process stays alive if browser disconnects mid-generation.
    thread = threading.Thread(target=_run_tracked_generation, daemon=False)
    try:
        if _dir_pid:
            # Publish, lease, recheck repair cancellation, and start under one
            # registry boundary. If cancel scanned before this child existed,
            # its operation-scoped event is observed here before generation;
            # if it scans after, the job is already visible to that scan.
            with _pipeline_lock:
                _jobs[job_id] = job
                _pipeline_child_jobs.setdefault(_dir_pid, set()).add(job_id)
                if _detached_operation and _repair_operation_id:
                    repair_control = _pipeline_repairs.get(_dir_pid)
                    if (
                        repair_control is not None
                        and repair_control.get("operation_id")
                            == _repair_operation_id
                        and repair_control["cancel_event"].is_set()
                    ):
                        request_cancel(job)
                        _skip_generation = True
                elif not _detached_operation:
                    pipeline_cancelled = (
                        _pipelines.get(_dir_pid, {}).get("status")
                        == "cancelled"
                    )
                    if pipeline_cancelled:
                        request_cancel(job)
                thread.start()
        else:
            _jobs[job_id] = job
            thread.start()
    except BaseException:
        if _dir_pid:
            with _pipeline_lock:
                child_jobs = _pipeline_child_jobs.get(_dir_pid)
                if child_jobs is not None:
                    child_jobs.discard(job_id)
                    if not child_jobs:
                        _pipeline_child_jobs.pop(_dir_pid, None)
        raise

    # Wait for completion, mirroring job progress to pipeline status
    def _activity_signature(current_job: dict) -> tuple:
        clip_outputs = current_job.get("clip_output_files") or {}
        return (
            current_job.get("status"),
            current_job.get("step", 0),
            current_job.get("total_steps", 0),
            current_job.get("phase", ""),
            current_job.get("message", ""),
            len(current_job.get("output_files") or []),
            len(clip_outputs) if isinstance(clip_outputs, dict) else 0,
        )

    deadline = time.monotonic() + timeout_s
    last_activity = _activity_signature(job)
    _abort_signalled = False
    while True:
        j = _jobs.get(job_id)
        if not j:
            raise RuntimeError("Job disappeared")
        activity = _activity_signature(j)
        if activity != last_activity:
            last_activity = activity
            deadline = time.monotonic() + timeout_s
        if j["status"] == "completed":
            return _director_job_outputs(j)
        if j["status"] == "cancelled":
            # Keep whatever clips finished before the abort (multi-clip
            # jobs accrue output_files per clip) — callers tolerate a
            # partial or empty list and check the pipeline status.
            print(f"[Pipeline] Job {job_id} cancelled")
            # Cancellation is published immediately. Settle the child only in
            # this background pipeline thread so it can publish files that
            # completed before the abort took effect.
            thread.join(timeout=_GENERATION_SETTLE_GRACE_S)
            if thread.is_alive():
                print(
                    f"[Pipeline] Job {job_id} is still shutting down; "
                    "pipeline remains busy"
                )
            settled = _jobs.get(job_id) or j
            settled_outputs = _director_job_outputs(settled)
            if _detached_operation:
                raise GenerationCancelledError(settled_outputs)
            return settled_outputs
        if j["status"] == "failed":
            err = j.get("error") or "Generation failed"
            print(f"[Pipeline] Job {job_id} failed: {err}")
            if _dir_pid and not _detached_operation and params.get("generation_mode") == "video":
                raise _GenerationFailedError(err, _director_job_outputs(j))
            raise RuntimeError(err)
        # Backstop for stop_pipeline's abort: if the pipeline was cancelled
        # while this job runs (e.g. the job was submitted in the window
        # after the stop endpoint scanned _jobs), signal abort from here.
        if _dir_pid and not _detached_operation and not _abort_signalled:
            with _pipeline_lock:
                _cancelled = _pipelines.get(_dir_pid, {}).get("status") == "cancelled"
            if _cancelled:
                _abort_pipeline_jobs(_dir_pid)
                _abort_signalled = True
        # Mirror denoising progress and the adaptive clip/project ETA to the
        # pipeline status. Preserve current/total: those fields belong to the
        # high-level Director phase, while current_clip/total_clips describe
        # the video task queue.
        if _dir_pid:
            with _pipeline_lock:
                p = _pipelines.get(_dir_pid)
                if p and "progress" in p:
                    if (
                        j.get("step", 0) > 0
                        or j.get("total_steps", 0) > 0
                        or j.get("current_clip")
                    ):
                        p["progress"]["step"] = j.get("step", 0)
                        p["progress"]["total_steps"] = j.get("total_steps", 0)
                        p["progress"]["message"] = (
                            j.get("phase")
                            or j.get("message")
                            or "Generating..."
                        )
                    eta_updated_at = j.get("eta_updated_at")
                    try:
                        eta_age = max(0.0, time.time() - float(eta_updated_at))
                    except (TypeError, ValueError):
                        eta_age = 0.0
                    for source_key, target_key in (
                        ("clip_eta_seconds", "clip_eta_seconds"),
                        ("project_eta_seconds", "project_eta_seconds"),
                    ):
                        value = j.get(source_key)
                        if isinstance(value, (int, float)):
                            p["progress"][target_key] = max(
                                0, int(round(float(value) - eta_age)),
                            )
                        elif source_key in j:
                            p["progress"][target_key] = None
                    for key in (
                        "current_clip",
                        "total_clips",
                        "eta_confidence",
                        "eta_basis",
                        "eta_history_samples",
                        "eta_history_match",
                        "clip_estimates",
                        "clip_completion_at",
                        "project_completion_at",
                    ):
                        if key in j:
                            p["progress"][key] = copy.deepcopy(j.get(key))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(1.0, max(0.01, remaining)))

    request_cancel(
        job,
        job_id=job_id,
        active_states=_active_gen_states or {},
    )
    thread.join(timeout=_GENERATION_SETTLE_GRACE_S)
    if thread.is_alive():
        print(
            f"[Pipeline] Timed-out job {job_id} is still shutting down; "
            "pipeline remains busy"
        )
    settled = _jobs.get(job_id) or job
    raise _GenerationTimeoutError(_director_job_outputs(settled))


def _update_pipeline(pid: str, **kwargs):
    """Thread-safe update; cancellation is an absorbing terminal state."""
    terminal_event = None
    with _pipeline_lock:
        pipeline = _pipelines.get(pid)
        if not pipeline:
            return False
        if pipeline.get("status") == "cancelled":
            # Finished clips may still be reported after an in-flight abort,
            # but no later phase, completion, or failure may replace Stop.
            if set(kwargs) - _CANCELLED_ARTIFACT_FIELDS:
                return False
        previous_status = str(pipeline.get("status") or "").lower()
        pipeline.update(kwargs)
        next_status = str(pipeline.get("status") or "").lower()
        if (
            next_status in {"completed", "failed"}
            and next_status != previous_status
        ):
            terminal_event = (dict(pipeline), next_status)

    if terminal_event is not None and callable(_terminal_callback):
        try:
            _terminal_callback(*terminal_event)
        except Exception:
            # A speaker/notification failure must never change the durable
            # Director result that was just published.
            pass
    return True


def _start_pipeline_worker(pid: str, *, resume: bool = False) -> None:
    """Start and track a Director worker until its ``finally`` completes."""
    thread = threading.Thread(
        target=_run_pipeline,
        args=(pid,),
        kwargs={"resume": resume},
        daemon=False,
    )
    with _pipeline_lock:
        if pid in _pipeline_threads:
            raise RuntimeError(f"Pipeline {pid} already has a worker")
        if _pipeline_child_jobs.get(pid):
            raise RuntimeError(
                f"Pipeline {pid} still has a generation child"
            )
        _pipeline_threads[pid] = thread
    try:
        thread.start()
    except BaseException as exc:
        with _pipeline_lock:
            if _pipeline_threads.get(pid) is thread:
                _pipeline_threads.pop(pid, None)
            pipeline = _pipelines.get(pid)
            if pipeline and pipeline.get("status") not in {
                "completed", "failed", "cancelled",
            }:
                pipeline["status"] = "failed"
                pipeline["phase"] = "failed"
                pipeline["error"] = f"Could not start pipeline worker: {exc}"
                pipeline["_completed_at"] = time.time()
                pipeline["progress"] = {
                    "current": 0,
                    "total": 0,
                    "message": "Could not start pipeline worker",
                    "step": 0,
                    "total_steps": 0,
                }
        _save_pipeline_state(pid)
        raise


def start_pipeline(params: dict) -> str:
    """Start a new director pipeline. Returns pipeline_id."""
    # Internal resume metadata must never be accepted from a fresh API request.
    # Otherwise a caller could nominate unrelated workspace media as this
    # pipeline's generated anchor and later influence repair/cleanup behavior.
    params.pop("generated_reference_image_filename", None)
    params.pop("_director_shot_image_policy", None)
    params.pop("_director_video_execution_profile", None)
    params.pop("_director_asset_manifest", None)
    params.pop("_director_planning_checkpoint", None)
    _director_apply_omni_drive_audio(params)
    params["_director_shot_image_policy"] = (
        _resolve_fresh_shot_image_policy(params)
    )
    _validate_director_models(params)
    execution_profile = _create_director_video_execution_profile(params)
    if execution_profile.get("is_minimax_h3"):
        print(
            "[Pipeline] H3 Director execution profile: "
            f"{execution_profile.get('normalized_resolution')}, "
            f"{execution_profile.get('gpu_vram_gb', 0):g} GB, "
            f"one-pass max {execution_profile.get('effective_max_frames')} "
            f"frames ({execution_profile.get('effective_max_seconds', 0):.2f}s)"
            + (
                " [manual override]"
                if execution_profile.get("manual_override") else ""
            )
        )
    pid = uuid.uuid4().hex[:8]

    # Capture workspace at submission time — not at execution time
    workspace = params.pop("workspace", None)
    if workspace:
        # Resolve the output directory now, while we know the intended workspace
        from launch import _workspace_dir
        out_dir = _workspace_dir(workspace)
        print(f"[Pipeline] Workspace={workspace}, out_dir={out_dir}, wgp.save_path={_wgp.save_path}")
    else:
        out_dir = _wgp.save_path
        workspace = None
        print(f"[Pipeline] No workspace, using wgp.save_path={out_dir}")

    # Freeze lineage and own every input before the worker starts.  The queue
    # and Open & Edit flows may point at files in uploads or in an older
    # workspace; copying them here makes this revision self-contained.
    params.setdefault("_director_project_id", pid)
    _materialize_director_assets(params, out_dir, pid)
    prepared_plans = params.get("prepared_clip_plans")
    if not isinstance(prepared_plans, list):
        prepared_plans = []
    prepared_timeline = params.get("prepared_planned_clips")
    if not isinstance(prepared_timeline, list):
        prepared_timeline = []

    pipeline = {
        "id": pid,
        "status": "running",
        "phase": "planning",
        "auto_mode": params.get("auto_mode", True),
        "progress": {"current": 0, "total": 0, "message": "Starting...", "step": 0, "total_steps": 0},
        "clip_plans": copy.deepcopy(prepared_plans),
        "_planned_clips": copy.deepcopy(prepared_timeline),
        "clip_images": [],         # filenames of generated start images
        "output_files": [],
        "error": None,
        "created_at": time.time(),
        "params": params,
        "pause_reason": None,
        "workspace": workspace,
        "out_dir": out_dir,
        "_llm_log": copy.deepcopy(params.get("prepared_llm_log")),
        "_planning_checkpoint": {},
        # For LLM streaming: the frontend polls /api/v1/llm/stream-status
        "llm_streaming": False,
    }

    with _pipeline_lock:
        _pipelines[pid] = pipeline

    # Persist before LLM/model work.  Previously the first durable checkpoint
    # happened after planning, so a process crash during the longest LLM pass
    # left nothing for the Dashboard to reopen or resume.
    _save_pipeline_state(pid)

    # Non-daemon so pipeline survives browser disconnect during overnight runs.
    _start_pipeline_worker(pid)

    return pid


def get_pipeline(pid: str) -> Optional[dict]:
    with _pipeline_lock:
        p = _pipelines.get(pid)
        return dict(p) if p else None


def get_pipeline_drafts(pid: str, out_dir: str) -> Optional[list]:
    live = get_pipeline(pid)
    if live is not None:
        return copy.deepcopy(live.get("_llm_drafts") or [])
    saved = load_pipeline_state(out_dir, pid)
    return copy.deepcopy(saved.get("llm_drafts") or []) if saved else None


def get_pipeline_status(pid: str, out_dir: str) -> Optional[dict]:
    """Return live status or a terminal disk snapshot after a UI reconnect.

    Browser tabs can survive a Maestro restart while the in-memory registry
    cannot. Returning the saved terminal/crashed state lets the frontend stop
    polling instead of issuing a 404 every two seconds forever.
    """

    live = get_pipeline(pid)
    if live is not None:
        # Publish the model-adapted timeline explicitly. Director may begin
        # with broad music-analysis sections and then split them onto the
        # selected model's native shot lattice. Keeping this only under the
        # private ``_planned_clips`` key left the browser displaying stale
        # pre-adaptation durations while shorter clips were actually queued.
        planned_clips = (
            live.get("_planned_clips")
            or (live.get("params") or {}).get("planned_clips")
            or []
        )
        live["planned_clips"] = copy.deepcopy(planned_clips)
        return live
    saved = load_pipeline_state(out_dir, pid)
    if not saved:
        return None

    saved_status = str(saved.get("status") or "unknown").strip().lower()
    if saved_status not in {"completed", "failed", "cancelled", "crashed"}:
        saved_status = "crashed"
    # Keep the existing live-status API contract for older browser bundles:
    # they already stop polling on "failed" but do not know "crashed".
    response_status = "failed" if saved_status == "crashed" else saved_status
    clips = saved.get("clips") or []
    message = {
        "completed": "Director generation completed",
        "cancelled": "Director generation cancelled",
        "failed": "Director generation failed",
        "crashed": "Director generation was interrupted when Maestro stopped",
    }.get(saved_status, "Saved Director generation")
    saved_progress = saved.get("progress")
    if not isinstance(saved_progress, dict):
        saved_progress = {}
    checkpoint = saved.get("planning_checkpoint")
    if not saved_progress and isinstance(checkpoint, dict):
        completed_sequences = checkpoint.get("completed_sequences")
        checkpoint_current = int(
            checkpoint.get("completed_sequence_count")
            or (
                len(completed_sequences)
                if isinstance(completed_sequences, dict) else 0
            )
        )
        checkpoint_total = int(checkpoint.get("total_sequences") or 0)
        if checkpoint_current or checkpoint_total:
            saved_progress = {
                "current": checkpoint_current,
                "total": checkpoint_total,
                "message": (
                    f"Saved {checkpoint_current}/{checkpoint_total} planning "
                    "segments; Resume continues from this checkpoint"
                ),
                "step": 0,
                "total_steps": 0,
                "planning_stage": str(checkpoint.get("stage") or "planning"),
            }
    restored_progress = {
        "current": len([
            clip for clip in clips if clip.get("video_filename")
        ]),
        "total": len(clips),
        "message": message,
        "step": 0,
        "total_steps": 0,
        **copy.deepcopy(saved_progress),
    }
    restored_progress["message"] = (
        str(saved_progress.get("message") or message)
    )

    return {
        "id": pid,
        "status": response_status,
        "phase": saved.get("phase") or response_status,
        "auto_mode": bool(saved.get("auto_mode", True)),
        "progress": restored_progress,
        "clip_plans": [{
            "image_prompt": clip.get("image_prompt", ""),
            "video_prompt": clip.get("video_prompt", ""),
            "window_prompts": clip.get("window_prompts", []) or [],
            "keyframe_prompts": clip.get("keyframe_prompts", []) or [],
            "_director_prompt_user_edited": bool(
                clip.get("_director_prompt_user_edited")
            ),
            "_director_visual_style": clip.get("_director_visual_style", ""),
        } for clip in clips],
        "planned_clips": [
            copy.deepcopy(clip.get("planned_clip"))
            for clip in clips
            if isinstance(clip.get("planned_clip"), dict)
        ],
        "clip_images": [
            clip.get("start_image_filename") or "" for clip in clips
        ],
        "output_files": saved.get("output_files", []) or [],
        "draft_final": copy.deepcopy(saved.get("draft_final")),
        "render_stage": saved.get("render_stage"),
        "clip_takes": [copy.deepcopy(clip.get("takes") or []) for clip in clips],
        "clip_selected_take_ids": {
            str(index): clip.get("selected_take_id")
            for index, clip in enumerate(clips)
            if clip.get("selected_take_id")
        },
        "error": saved.get("error") or (
            "Maestro no longer has a live worker for this Director run."
            if saved_status == "crashed" else None
        ),
        "pause_reason": None,
        "llm_streaming": False,
        "recovered_from_disk": True,
    }


def continue_pipeline(pid: str, updates: Optional[dict] = None):
    """Resume a paused pipeline, optionally with updated clip_plans."""
    with _pipeline_lock:
        p = _pipelines.get(pid)
        if not p or p["status"] != "paused":
            return False
        if updates:
            if "clip_plans" in updates:
                p["clip_plans"] = updates["clip_plans"]
        p["status"] = "running"
        p["pause_reason"] = None
    return True


def _find_pipeline_state_file(pid: str, out_dir: str) -> Optional[str]:
    """Locate a saved pipeline JSON by id under out_dir or a workspace subdir."""
    fname = f"{_PIPELINE_FILE_PREFIX}{pid}.json"
    candidates = [os.path.join(out_dir, fname)] + [
        os.path.join(directory, fname)
        for _workspace, directory in _pipeline_search_dirs(out_dir)[1:]
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def resume_pipeline(pid: str, out_dir: str) -> tuple[bool, str]:
    """Rehydrate a crashed pipeline from disk and re-run it.

    Reuses completed long-form planning batches, a finished plan, and start
    images whenever each is present. A planning-stage interruption resumes at
    its first unfinished sequence; a later crash can skip planning entirely
    and rerun only the missing generation work. Returns (ok, message).
    Requires a state file that carries the full params snapshot (written since
    the resume feature shipped) — older crash files cannot be resumed
    faithfully and report so.
    """
    with _pipeline_lock:
        existing = _pipelines.get(pid)
        if (
            pid in _pipeline_threads
            or bool(_pipeline_child_jobs.get(pid))
            or pid in _pipeline_starting
            or pid in _pipeline_operations
            or pid in _pipeline_deleting
            or (
                existing
                and existing.get("status") in (
                    "running", "queued", "planning",
                )
            )
        ):
            return False, "Pipeline is already running."
        _pipeline_starting.add(pid)
    try:
        return _resume_pipeline_reserved(pid, out_dir)
    finally:
        with _pipeline_lock:
            _pipeline_starting.discard(pid)


def _resume_pipeline_reserved(pid: str, out_dir: str) -> tuple[bool, str]:
    """Resume implementation after ``pid`` has been atomically reserved."""
    state_path = _find_pipeline_state_file(pid, out_dir)
    if not state_path:
        return False, "No saved state found for this pipeline."
    try:
        with _pipeline_file_lock:
            with open(state_path, "r", encoding="utf-8") as f:
                data = repair_payload(json.load(f))
            if _repair_saved_h3_frame_lattice(data):
                _write_pipeline_json_unlocked(state_path, data)
    except Exception as e:
        return False, f"Could not read saved pipeline state: {e}"

    params = data.get("_params_snapshot")
    if not isinstance(params, dict):
        return False, (
            "This pipeline was created before resume support and can't be "
            "resumed — start a new generation."
        )

    params["_director_shot_image_policy"] = (
        _saved_pipeline_shot_image_policy(data)
    )

    try:
        _validate_director_models(params, stages=("video",))
    except DirectorModelCompatibilityError as exc:
        return False, str(exc)

    video_model = params.get("video_model") or data.get("video_model")
    try:
        resume_model_def = _wgp.get_model_def(video_model) or {}
        execution_profile = _saved_director_video_execution_profile(
            data,
            model_def=resume_model_def,
        )
    except ValueError as exc:
        return False, str(exc)
    params["_director_video_execution_profile"] = execution_profile
    params.setdefault("video_params", {})
    if execution_profile.get("normalized_resolution"):
        params["video_params"]["resolution"] = execution_profile[
            "normalized_resolution"
        ]

    # Rebuild the generation-driving structures from the saved per-clip state.
    saved_clips = data.get("clips", []) or []
    try:
        saved_frame_values = []
        for index, saved_clip in enumerate(saved_clips):
            planned = saved_clip.get("planned_clip") or {}
            frames = planned.get("duration_frames")
            saved_frame_values.append(frames)
            if frames is not None:
                validate_director_execution_frames(
                    execution_profile,
                    frames,
                    label=f"Saved Director shot {index + 1}",
                )
        _validate_saved_profile_for_current_hardware(
            data,
            execution_profile,
            resume_model_def,
            saved_frame_values,
        )
    except ValueError as exc:
        return False, str(exc)
    clip_plans = [{
        "image_prompt": c.get("image_prompt", ""),
        "video_prompt": c.get("video_prompt", ""),
        "visual_changes": c.get("visual_changes", []) or [],
        "image_source": c.get("image_source", "original"),
        "keyframe_prompts": c.get("keyframe_prompts", []) or [],
        "window_prompts": c.get("window_prompts", []) or [],
        "window_count": c.get("window_count", 1),
        "shot_reference_cast": c.get("shot_reference_cast"),
        "_director_dialogue_beats": (
            c.get("_director_dialogue_beats", []) or []
        ),
        "_director_subjects_on_screen": (
            c.get("_director_subjects_on_screen", []) or []
        ),
        "_director_duration_sec": c.get("_director_duration_sec"),
        "_director_authored_duration_sec": c.get(
            "_director_authored_duration_sec"
        ),
        "_director_prompt_user_edited": bool(
            c.get("_director_prompt_user_edited")
        ),
        "_director_vocal_contract": c.get("_director_vocal_contract"),
        "_director_h3_source_prompt": c.get("_director_h3_source_prompt"),
        "_director_h3_compiled_prompt": c.get("_director_h3_compiled_prompt"),
        "_director_h3_prompt_mode": c.get("_director_h3_prompt_mode"),
        "_director_h3_model_family": c.get("_director_h3_model_family"),
        "_director_speaker_registry": c.get("_director_speaker_registry"),
        "_director_project_context": c.get("_director_project_context"),
        "_director_environment": c.get("_director_environment"),
        "_director_visual_style": c.get("_director_visual_style", ""),
        "_director_opening_blocking": c.get("_director_opening_blocking"),
        "_director_closing_blocking": c.get("_director_closing_blocking"),
        "_director_audio_plan": c.get("_director_audio_plan"),
        "_director_audio_policy": c.get("_director_audio_policy"),
        "_director_dialogue_manifest_authoritative": c.get("_director_dialogue_manifest_authoritative"),
        "_director_source_contract": c.get("_director_source_contract"),
        "_director_music_narrative": c.get("_director_music_narrative"),
        "_director_music_arc": c.get("_director_music_arc"),
        "_director_source_event_ids": c.get("_director_source_event_ids"),
        "_director_physical_state": c.get("_director_physical_state"),
    } for c in saved_clips]
    planned_clips = [c.get("planned_clip") for c in saved_clips]
    clip_images = [c.get("start_image_filename") for c in saved_clips]
    clip_keyframes = [c.get("keyframe_filenames", []) or [] for c in saved_clips]

    workspace = data.get("workspace") if data.get("workspace") not in ("default", None) else None
    resume_out_dir = os.path.dirname(state_path)

    pipeline = {
        "id": pid,
        "status": "running",
        "phase": "resuming",
        "auto_mode": params.get("auto_mode", True),
        "progress": {"current": 0, "total": 0, "message": "Resuming…", "step": 0, "total_steps": 0},
        "clip_plans": clip_plans,
        "_planned_clips": planned_clips,
        "clip_images": clip_images,
        "_clip_keyframes": clip_keyframes,
        "_clip_video_files": [
            c.get("video_filename") for c in saved_clips
        ],
        "_clip_video_source_spans": [
            copy.deepcopy(c.get("video_source_span")) for c in saved_clips
        ],
        "output_files": data.get("output_files", []) or [],
        "_llm_log": data.get("llm_log"),
        "_llm_drafts": copy.deepcopy(data.get("llm_drafts") or []),
        "_planning_checkpoint": copy.deepcopy(
            data.get("planning_checkpoint") or {}
        ),
        "error": None,
        "created_at": data.get("created_at") or time.time(),
        "params": params,
        "pause_reason": None,
        "workspace": workspace,
        "out_dir": resume_out_dir,
        "llm_streaming": False,
    }
    with _pipeline_lock:
        _pipelines[pid] = pipeline

    _start_pipeline_worker(pid, resume=True)
    return True, "resumed"


def _abort_pipeline_jobs(pid: str):
    """Signal wgp abort for this pipeline's queued/running generation jobs.

    Mirrors the Studio cancel endpoint (launch.cancel_job): flip the job's
    gen-state abort flag and the model's _interrupt so the denoise loop
    stops within a step. Without this, Stop only takes effect at the next
    phase/clip boundary — the in-flight clip runs to completion, 10+
    minutes of GPU work after the user pressed Stop on slower cards.
    """
    if not _jobs:
        return
    for job_id, job in list(_jobs.items()):
        params = job.get("params") or {}
        if params.get("_director_pipeline_id") != pid:
            continue
        result = request_cancel(
            job,
            job_id=job_id,
            active_states=_active_gen_states or {},
        )
        if result.abort_signalled:
            print(f"[Pipeline {pid}] Abort signalled for in-flight job {job_id}")


def stop_pipeline(pid: str) -> bool:
    with _pipeline_lock:
        p = _pipelines.get(pid)
        if not p or p.get("status") in ("completed", "failed", "cancelled"):
            return False
        p["status"] = "cancelled"
        p["phase"] = "cancelled"
        p["pause_reason"] = None
        p["_completed_at"] = time.time()
        p["progress"] = {
            "current": 0,
            "total": 0,
            "message": "Cancelled",
            "step": 0,
            "total_steps": 0,
        }
    _abort_pipeline_jobs(pid)
    persisted = _save_pipeline_state(pid)
    with _pipeline_lock:
        current = _pipelines.get(pid)
        if current is not None:
            current["_state_persisted"] = persisted
    return True


def _with_pipeline_diagnostics(function):
    @wraps(function)
    def run(pid, *args, **kwargs):
        from services.enhancement_diagnostics import capture_drafts

        def save_drafts(drafts):
            with _pipeline_lock:
                record = _pipelines.get(pid)
                if record is None:
                    return
                if drafts == (record.get("_llm_drafts") or []):
                    return
                record["_llm_drafts"] = drafts
            _save_pipeline_state(pid)

        previous = (get_pipeline(pid) or {}).get("_llm_drafts") or []
        with capture_drafts(previous, on_change=save_drafts):
            return function(pid, *args, **kwargs)
    return run


@_with_pipeline_diagnostics
def _run_pipeline(pid: str, resume: bool = False):
    """Main pipeline thread — runs the full Director flow.

    When resume=True the pipeline was rehydrated from a crashed state
    (see resume_pipeline): bounded planning resumes from its durable
    checkpoint when no final plan exists; planning + prompt-polish are skipped
    when saved clip_plans are present; and start-image generation is skipped
    when the saved images still exist on disk. A crash hours into a run no
    longer throws away completed LLM planning.
    """
    try:
        with _pipeline_lock:
            p = _pipelines.get(pid)
            if not p or p.get("status") == "cancelled":
                return
        params = p["params"]
        pipeline_out_dir = p.get("out_dir") or _wgp.save_path
        pipeline_workspace = p.get("workspace")
        shot_image_policy = _director_effective_shot_image_policy(params)
        requires_shot_images = shot_images_required(shot_image_policy)

        # Work already completed before a crash (empty on a fresh run).
        resume_plans = (p.get("clip_plans") or None) if resume else None
        resume_images = (p.get("clip_images") or None) if resume else None
        prepared_plans = (
            copy.deepcopy(params.get("prepared_clip_plans"))
            if not resume and isinstance(params.get("prepared_clip_plans"), list)
            else None
        )
        prepared_timeline = (
            copy.deepcopy(params.get("prepared_planned_clips"))
            if isinstance(params.get("prepared_planned_clips"), list)
            else []
        )
        reused_plan = bool(resume_plans or prepared_plans)

        pipeline_type = params.get("pipeline_type", "music_video")  # music_video | short_film_audio | short_film_story
        auto_mode = params.get("auto_mode", True)

        # ── Disk preflight ─────────────────────────────────────────────
        # A Director run writes gigabytes (per-clip images + video + the
        # final concat). Fail fast with a clear message instead of dying
        # halfway through with a truncated "No space left on device" write.
        try:
            import shutil as _shutil
            free_gb = _shutil.disk_usage(pipeline_out_dir).free / (1024 ** 3)
            if free_gb < 3:
                raise RuntimeError(
                    f"Only {free_gb:.1f} GB free on the output drive — not "
                    f"enough for a Director run. Free up space and try again."
                )
        except RuntimeError:
            raise
        except Exception:
            pass  # disk_usage can fail on odd mounts; don't block on the check itself

        # ── Wait for GPU if jobs are running ────────────────────────────
        # LLM needs GPU (CUDA), so we must wait for generation queue to drain.
        # In auto mode this is expected (fire-and-forget). In non-auto mode
        # the user is waiting interactively, so we still wait but they can cancel.
        if not _wait_for_gpu(pid):
            return  # cancelled while waiting

        # ── Phase 1: LLM Planning ──────────────────────────────────────
        _update_pipeline(pid, phase="planning", llm_streaming=True,
                         progress={"current": 0, "total": 1, "message": "Planning with LLM...", "step": 0, "total_steps": 0})

        planning_start = time.time()
        if resume_plans:
            # Reuse the planning that already succeeded before the crash.
            clip_plans = resume_plans
            planned_clips = p.get("_planned_clips") or []
            print(f"[Pipeline {pid}] Resume: reusing {len(clip_plans)} planned clips — skipping LLM planning + polish")
        elif prepared_plans:
            # Open & Edit and queued variants submit the exact reviewed prompts
            # as a new immutable revision.  Running the LLM over them again
            # would defeat reproducibility and can reorder dialogue.
            clip_plans = prepared_plans
            planned_clips = prepared_timeline or params.get("planned_clips") or []
            print(
                f"[Pipeline {pid}] Prepared revision: reusing "
                f"{len(clip_plans)} reviewed clip prompt(s)."
            )
        else:
            try:
                clip_plans, planned_clips = _run_planning(pid, params, pipeline_type)
            except InterruptedError:
                print(
                    f"[Pipeline {pid}] Director planning stopped; the latest "
                    "completed planning checkpoint remains resumable."
                )
                _save_pipeline_state(pid)
                return
            except Exception as plan_err:
                from services.enhancement_diagnostics import record_rejection
                record_rejection([str(plan_err)], stage="Director planning")
                print(f"[Pipeline] Planning error: {plan_err}")
                import traceback
                traceback.print_exc()
                raise
        planning_time = time.time() - planning_start

        if not clip_plans:
            raise RuntimeError("Planning produced no clip plans")

        source_clip_count = len(clip_plans)
        if resume_plans and params.get("_director_title_card_source_clip_count"):
            try:
                source_clip_count = int(
                    params["_director_title_card_source_clip_count"]
                )
            except (TypeError, ValueError, OverflowError):
                source_clip_count = len(clip_plans)

        # Bounded H3 and lip-sync-critical LTX-2.5 music videos need native
        # independent shots. Convert the plan before prompt polish and image
        # generation so every downstream artifact (start images, exact audio
        # slices, repair metadata, and generated clips) shares one timeline.
        if not resume_plans or pipeline_type == "music_video":
            video_model = params.get("video_model") or "ltx2_22B_distilled_1_1"
            try:
                selected_video_def = _wgp.get_model_def(video_model) or {}
            except Exception:
                selected_video_def = {}
            selected_strategy = video_strategy(selected_video_def)
            ltx25_max_frames = _music_video_max_shot_frames(
                params,
                selected_video_def,
                pipeline_type=pipeline_type,
            )
            if (
                selected_strategy in {BOUNDED_START_END, OMNI_REFERENCE}
                or ltx25_max_frames is not None
            ):
                minimum_frames = int(selected_video_def.get("frames_minimum") or 124)
                maximum_frames = (
                    ltx25_max_frames
                    if ltx25_max_frames is not None
                    else _director_effective_max_frames(
                        params, selected_video_def,
                    )
                )
                frame_step = int(selected_video_def.get("frames_steps") or 17)
                original_count = len(clip_plans)
                original_plans = clip_plans
                clip_plans, planned_clips = prepare_director_timeline(
                    params, clip_plans, planned_clips, repair_review_only=bool(resume_plans),
                )
                if resume_plans and len(clip_plans) != original_count:
                    raise ValueError(
                        "The recovered music cuts need additional shots at this model's clip limit. "
                        "Re-plan the project in Director before rendering."
                    )
                if clip_plans is not original_plans and prepared_plans:
                    # Keep reviewed source images attached when a model/cap
                    # change divides their original scenes into native shots.
                    source_images = params.get("prepared_clip_image_paths") or []
                    if len(source_images) == original_count:
                        params["prepared_clip_image_paths"] = [
                            source_images[plan["_director_source_clip_indices"][0]]
                            for plan in clip_plans
                        ]
                params["_director_video_strategy"] = selected_strategy
                params["planned_clips"] = planned_clips
                if not resume_plans or clip_plans is not original_plans:
                    print(
                        f"[Pipeline {pid}] Adapted {original_count} planned scene(s) "
                        f"to {len(clip_plans)} native {video_model} shot(s) "
                        f"({minimum_frames}-{maximum_frames} frames, step {frame_step})."
                    )

        # Store planned clips for persistence
        title_card_specs = _director_title_cards_for_pipeline(
            params, clip_count=source_clip_count,
        )
        params["title_cards"] = copy.deepcopy(title_card_specs)
        params["_director_title_card_source_clip_count"] = source_clip_count
        if title_card_specs:
            existing_resolved = params.get("_director_title_cards_resolved")
            if resume_plans and isinstance(existing_resolved, list):
                resolved_title_cards = normalize_director_title_cards(
                    existing_resolved,
                    clip_count=len(clip_plans),
                    advisory=params.get("_director_title_cards_advisory") is True,
                    pipeline_type=str(params.get("pipeline_type") or "music_video"),
                    has_source_audio=bool(params.get("audio_path")),
                    seamless=bool(params.get("seamless", True)),
                )
            else:
                advisory_cards = params.get("_director_title_cards_advisory") is True
                resolved_title_cards = _resolve_director_title_card_anchors(
                    title_card_specs,
                    source_clip_count=source_clip_count,
                    clip_plans=clip_plans,
                    planned_clips=planned_clips,
                    advisory=advisory_cards,
                )
                resolved_title_cards = normalize_director_title_cards(
                    resolved_title_cards,
                    clip_count=len(clip_plans),
                    advisory=advisory_cards,
                    pipeline_type=str(params.get("pipeline_type") or "music_video"),
                    has_source_audio=bool(params.get("audio_path")),
                    seamless=bool(params.get("seamless", True)),
                )
            params["_director_title_cards_resolved"] = resolved_title_cards
        else:
            params["_director_title_cards_resolved"] = []
        _update_pipeline(pid, _planned_clips=planned_clips)
        if title_card_specs:
            _save_pipeline_state(pid)

        # Capture LLM logs — collect all passes from the pipeline's accumulated log
        try:
            from services import llm_service
            # The pipeline accumulates logs via _append_llm_log during planning
            accumulated = _pipelines.get(pid, {}).get("_llm_passes", [])
            # Also capture the final state as a fallback
            if not accumulated:
                accumulated = [{
                    "pass": "planning",
                    "system_prompt": getattr(llm_service, '_last_system_prompt', '') or '',
                    "user_prompt": getattr(llm_service, '_last_user_prompt', '') or '',
                    "response_text": getattr(llm_service, '_stream_buffer', '') or '',
                    "thinking_text": getattr(llm_service, '_last_thinking_text', None),
                    "generation_metrics": dict(
                        getattr(llm_service, '_last_generation_metrics', {}) or {}
                    ),
                }]
            llm_log = {
                "provider": params.get("llm_provider", "local"),
                "model_id": params.get("llm_model_id", ""),
                "passes": accumulated,
                # Keep flat fields for backward compat — use last pass
                "system_prompt": accumulated[-1].get("system_prompt", "") if accumulated else "",
                "response_text": accumulated[-1].get("response_text", "") if accumulated else "",
                "thinking_text": accumulated[-1].get("thinking_text") if accumulated else None,
                "generation_metrics": accumulated[-1].get("generation_metrics", {}) if accumulated else {},
                "planning_time_sec": round(planning_time, 2),
            }
            # On resume, keep the rehydrated original log instead of clobbering
            # it with an empty re-capture (there was no fresh planning stream).
            if not reused_plan:
                _update_pipeline(pid, _llm_log=llm_log)
        except Exception:
            pass

        # ── Optional: Third-pass prompt polish ────────────────────────
        services = _wgp.server_config.get("services", {}) if _wgp else {}
        # Default "third_pass" is model-aware. Architectures that benefit
        # from a dialect rewrite keep it; native H3 video prompts bypass the
        # creative rewrite and proceed to deterministic continuity/dialogue
        # preflight. H3-generated image prompts can still be polished for the
        # selected image model.
        polish_mode = services.get("director_prompt_polish", "third_pass")

        # Snapshot pre-polish prompts for comparison. ``copy`` is imported at
        # module scope because prepared queue revisions use it much earlier in
        # this function, before the GPU wait. A function-local import makes
        # Python treat the name as an uninitialized local on that path.
        _update_pipeline(pid, _clip_plans_pre_polish=copy.deepcopy(clip_plans))

        # On resume the saved clip_plans are ALREADY polished — re-polishing
        # would compound edits and drift the prompts, so skip the whole block.
        if reused_plan:
            pass
        elif polish_mode == "third_pass" and clip_plans:
            try:
                from services.director.prompt_polish import (
                    polish_prompts_third_pass,
                    should_polish_director_video_prompts,
                )
                provider = services.get("llm_provider", "local")
                nsfw = services.get("nsfw_mode", False) and provider not in {"openai", "anthropic"}
                video_model = params.get("video_model", "")
                image_model = params.get("image_model", "")
                polish_video_prompts = should_polish_director_video_prompts(
                    video_model
                )
                polish_image_prompts = bool(requires_shot_images)
                if polish_video_prompts or polish_image_prompts:
                    polish_label = (
                        "Polishing generated image prompts..."
                        if not polish_video_prompts
                        else "Polishing prompts (3rd pass)..."
                    )
                    _update_pipeline(
                        pid,
                        phase="polishing_prompts",
                        llm_streaming=False,
                        progress={
                            "current": 0,
                            "total": len(clip_plans),
                            "message": polish_label,
                            "step": 0,
                            "total_steps": 0,
                        },
                    )
                else:
                    _update_pipeline(
                        pid,
                        _polish_mode_used="h3_native_preflight",
                    )
                    print(
                        f"[Pipeline {pid}] Skipping creative third-pass "
                        "polish for native MiniMax H3 video prompts; "
                        "deterministic continuity and dialogue preflight "
                        "remain enabled."
                    )
                video_loras = (params.get("video_loras") or {}).get("activated_loras", [])
                image_loras = (params.get("image_loras") or {}).get("activated_loras", [])
                ref_paths = []
                rip = params.get("reference_image_path")
                if rip:
                    ref_paths.append(rip)
                for cp in (params.get("character_ref_paths") or []):
                    if cp:
                        ref_paths.append(cp)
                # Pass character profiles into polish so the LLM has a
                # definitive name → descriptor mapping. Without this, polish
                # silently substitutes generic "the woman" / "the man" for
                # any character name it encounters — catastrophic for
                # non-human characters (Lumi the unicorn became "the woman"
                # in test 03). characters comes from params.characters,
                # the same list passed to the planner.
                characters = params.get("characters", []) or []
                if polish_video_prompts or polish_image_prompts:
                    from services.enhance_guides import model_architecture

                    clip_plans = polish_prompts_third_pass(
                        clip_plans, video_model, image_model, nsfw,
                        video_loras=video_loras, image_loras=image_loras,
                        image_paths=ref_paths or None,
                        characters=characters,
                        preserve_video_character_names=(
                            model_architecture(video_model).lower().startswith("minimax_h3")
                            and shot_image_policy in {
                                SHOT_IMAGE_PROMPT_ONLY,
                                SHOT_IMAGES_DIRECT_REFERENCES,
                            }
                        ),
                        polish_video_prompts=polish_video_prompts,
                        polish_image_prompts=polish_image_prompts,
                    )
                    _capture_llm_pass(pid, "third_pass_polish")
                    print(
                        "[Pipeline] Model-aware third-pass polish completed "
                        f"for {len(clip_plans)} clips"
                    )
            except Exception as e:
                print(f"[Pipeline] Prompt polish failed (non-fatal): {e}")
        elif polish_mode in ("full_guide", "light_guide"):
            # For inject modes, polish happened inside the planner — note it in the log
            _update_pipeline(pid, _polish_mode_used=polish_mode)

        # Bounded shots have no semantic memory of the preceding generation.
        # Re-attach the stored world/location anchor after any LLM polish so a
        # rewrite cannot reduce a recognizable set to a generic room.
        clip_plans = apply_independent_shot_context(clip_plans)
        _apply_h3_music_audio_contract(params.get("video_model", ""), clip_plans, params)
        _preflight_h3_director_prompts(
            params.get("video_model", ""),
            clip_plans,
            pid=pid,
        )

        _update_pipeline(pid, clip_plans=clip_plans, llm_streaming=False)
        _save_pipeline_state(pid)  # Save after planning

        # Check cancellation
        if _pipelines[pid]["status"] == "cancelled":
            return

        # In non-auto mode, pause for user review after planning
        if not auto_mode:
            _update_pipeline(pid, status="paused", pause_reason="review_prompts",
                             progress={"current": 1, "total": 3, "message": "Review prompts", "step": 0, "total_steps": 0})
            _save_pipeline_state(pid)  # Save paused state so Dashboard shows it
            _wait_for_resume(pid)
            if _pipelines[pid]["status"] == "cancelled":
                return
            # Reload clip_plans in case user edited them
            clip_plans = _pipelines[pid]["clip_plans"]

        # ── Phase 2: Generate Start Images ──────────────────────────────
        # Generate start images only when the selected model/policy uses them.
        # When no reference image was provided in that workflow,
        # _run_image_generation creates an establishing/anchor image first and
        # adopts it as the shared reference, so every clip shares a look —
        # instead of skipping image gen and going straight to text-to-video.
        if requires_shot_images:
            _update_pipeline(pid, phase="generating_images",
                             progress={"current": 0, "total": len(clip_plans), "message": "Generating start images...", "step": 0, "total_steps": 0})
        else:
            guidance_label = (
                "direct references"
                if shot_image_policy == SHOT_IMAGES_DIRECT_REFERENCES
                else "video prompts"
            )
            _update_pipeline(pid, phase="preparing_video",
                             progress={"current": 0, "total": len(clip_plans), "message": f"Using {guidance_label}; no shot images needed", "step": 0, "total_steps": 0})

        # ── Detect the reference's art style while the LLM is still up ──
        # One vision call naming the medium concretely; the phrase gets
        # prepended to every image prompt in _run_image_generation (see
        # the module-level "Reference art-style lock" note). Skipped when
        # already detected (resume) or the reference is photographic.
        from services import llm_service
        _style_ref = params.get("reference_image_path") or ""
        if (
            requires_shot_images
            and params.get("creative_author") != "connected_agent"
            and "_reference_style" not in params
            and _style_ref
            and os.path.isfile(_style_ref)
        ):
            _style_phrase = ""
            try:
                if llm_service.is_loaded() and getattr(llm_service, "_vision_available", False):
                    _style_raw = llm_service.generate(
                        _STYLE_DESCRIBE_PROMPT,
                        max_new_tokens=48,
                        temperature=0.1,
                        image_paths=[_style_ref],
                        enable_thinking=False,
                    )
                    _style_phrase = _normalize_style_phrase(_style_raw)
                    print(f"[Pipeline {pid}] Reference art style: {_style_phrase!r} (raw: {str(_style_raw)[:80]!r})")
            except Exception as e:
                print(f"[Pipeline {pid}] Style detection skipped (non-fatal): {e}")
            # Record even when empty ("" = photographic / undetected) so
            # resume doesn't re-run the detection.
            params["_reference_style"] = _style_phrase
            _update_pipeline(pid, _reference_style=_style_phrase)

        # Unload LLM to free VRAM
        try:
            if llm_service.is_loaded():
                llm_service.unload_model()
        except Exception as e:
            print(f"[Pipeline] LLM unload warning (non-fatal): {e}")

        # On resume, reuse the start images that already generated before the
        # crash — but only if every file still exists (a wiped/half-written
        # output dir falls back to regenerating them, which is safer than
        # feeding missing paths into video generation).
        _resume_imgs_ok = requires_shot_images and bool(resume_images) and all(
            f and os.path.isfile(os.path.join(pipeline_out_dir, f)) for f in resume_images
        )
        prepared_image_paths = params.get("prepared_clip_image_paths")
        if not isinstance(prepared_image_paths, list):
            prepared_image_paths = []
        _prepared_imgs_ok = bool(prepared_image_paths)
        if _prepared_imgs_ok:
            clip_images = _prepare_reviewed_shot_images(
                prepared_image_paths, len(clip_plans), pipeline_out_dir,
            )
            params["prepared_clip_image_paths"] = [
                os.path.join(pipeline_out_dir, name) for name in clip_images
            ]
            clip_keyframes = [[] for _ in clip_images]
            print(
                f"[Pipeline {pid}] Prepared revision: reusing "
                f"{len(clip_images)} reviewed scene image(s)."
            )
        elif not requires_shot_images:
            clip_images = [""] * len(clip_plans)
            clip_keyframes = [[] for _ in clip_plans]
            print(
                f"[Pipeline {pid}] Shot images skipped by saved policy "
                f"'{shot_image_policy}'."
            )
        elif _resume_imgs_ok:
            clip_images = resume_images
            clip_keyframes = p.get("_clip_keyframes") or [[] for _ in clip_images]
            print(f"[Pipeline {pid}] Resume: reusing {len(clip_images)} start images — skipping image generation")
        else:
            if resume_images:
                print(f"[Pipeline {pid}] Resume: saved start images missing on disk — regenerating")
            clip_images, clip_keyframes = _run_image_generation(pid, params, clip_plans, out_dir=pipeline_out_dir, workspace=pipeline_workspace)

        _update_pipeline(pid, clip_images=clip_images, _clip_keyframes=clip_keyframes)
        _save_pipeline_state(pid)  # Save after image generation

        if _pipelines[pid]["status"] == "cancelled":
            return

        if requires_shot_images or _prepared_imgs_ok:
            _require_video_start_images(
                clip_images, len(clip_plans), pipeline_out_dir,
            )

        # In non-auto mode, pause for image review
        if not auto_mode and requires_shot_images and not _prepared_imgs_ok:
            _update_pipeline(pid, status="paused", pause_reason="review_images",
                             progress={"current": 2, "total": 3, "message": "Review images", "step": 0, "total_steps": 0})
            _wait_for_resume(pid)
            if _pipelines[pid]["status"] == "cancelled":
                return

            # Review can be open for hours; a gallery cleanup or manual rename
            # during that pause must not silently turn a planned I2V shot into
            # unconditioned T2V.
            _require_video_start_images(
                clip_images, len(clip_plans), pipeline_out_dir,
            )

        # ── Phase 3: Generate Video ─────────────────────────────────────
        _update_pipeline(pid, phase="generating_video",
                         progress={"current": 0, "total": 1, "message": "Generating video...", "step": 0, "total_steps": 0})

        output_files = _run_video_generation(pid, params, clip_plans, planned_clips, clip_images, clip_keyframes, out_dir=pipeline_out_dir, workspace=pipeline_workspace)
        h3_seamless_config = _director_h3_frames_seamless_config(params)
        h3_seamless_source = (
            _director_find_master_output(
                output_files or [],
                clip_count=len(clip_plans),
                seamless=True,
            )
            if h3_seamless_config else None
        )

        # A Stop during the video phase lands here after the abort. Record
        # whatever clips finished (the Dashboard can rerun/rejoin them),
        # but don't overwrite the cancelled status with "completed".
        if _pipelines[pid]["status"] == "cancelled":
            print(f"[Pipeline {pid}] Cancelled during video generation — keeping {len(output_files or [])} finished clip(s)")
            artifacts = {"output_files": output_files or []}
            if not params.get("seamless", True):
                clip_videos = _clip_video_slots(
                    output_files or [], len(clip_plans),
                )
                if clip_videos:
                    artifacts["_clip_video_files"] = clip_videos
            _update_pipeline(pid, **artifacts)
            _save_pipeline_state(pid)
            return

        output_files = _apply_director_title_cards_to_outputs(
            pid,
            params,
            output_files or [],
            clip_plans,
            out_dir=pipeline_out_dir,
            abort_callback=lambda: (
                (get_pipeline(pid) or {}).get("status") == "cancelled"
            ),
        )

        completed_clip_videos = []
        completed_clip_video_source_spans = []
        if not params.get("seamless", True):
            completed_clip_videos = _clip_video_slots(
                output_files or [], len(clip_plans),
            )
        elif h3_seamless_config and h3_seamless_source:
            try:
                if len(planned_clips) != len(clip_plans):
                    raise ValueError(
                        "The saved Director clip plans do not match the shot count."
                    )
                (
                    completed_clip_videos,
                    completed_clip_video_source_spans,
                ) = _retain_h3_seamless_clip_assets(
                    pid=pid,
                    source_filename=h3_seamless_source,
                    planned_clips=planned_clips,
                    fps=h3_seamless_config["fps"],
                    out_dir=pipeline_out_dir,
                )
            except Exception as error:
                # Retention is a convenience for Dashboard retakes. Keep a
                # valid seamless master successful if its frame timeline or
                # media tools cannot establish exact clip boundaries.
                print(
                    f"[Pipeline {pid}] H3 seamless clip assets were not "
                    f"retained: {error}"
                )
        completed = _update_pipeline(
            pid,
            status="completed",
            phase="completed",
            output_files=output_files,
            _clip_video_files=completed_clip_videos,
            _clip_video_source_spans=completed_clip_video_source_spans,
            _completed_at=time.time(),
            progress={
                "current": 3, "total": 3, "message": "Done!",
                "step": 0, "total_steps": 0,
            },
        )
        if not completed:
            _update_pipeline(
                pid,
                output_files=output_files or [],
                _clip_video_files=completed_clip_videos,
                _clip_video_source_spans=completed_clip_video_source_spans,
            )
        _save_pipeline_state(pid)  # Save on completion

    except Exception as e:
        import traceback
        partial_outputs = getattr(e, "output_files", None)
        if partial_outputs:
            artifact_updates = {"output_files": partial_outputs}
            with _pipeline_lock:
                current_pipeline = _pipelines.get(pid) or {}
                current_plans = current_pipeline.get("clip_plans") or []
                current_params = current_pipeline.get("params") or {}
            if not current_params.get("seamless", True):
                clip_slots = _clip_video_slots(
                    partial_outputs, len(current_plans),
                )
                if clip_slots:
                    artifact_updates["_clip_video_files"] = clip_slots
            _update_pipeline(pid, **artifact_updates)
        with _pipeline_lock:
            cancelled_during_work = (
                (_pipelines.get(pid) or {}).get("status") == "cancelled"
            )
        if cancelled_during_work:
            print(
                f"[Pipeline {pid}] Cancelled during a bounded planning or "
                "generation unit; its latest checkpoint was preserved."
            )
            _save_pipeline_state(pid)
            return
        # Special-case the safety scanner. Don't print a stack trace for
        # safety violations — they're a clean refusal, not a crash, and
        # the user-visible message is purpose-built. Other exceptions
        # keep the existing traceback dump for debugging.
        try:
            from services.director.safety_scan import SafetyViolationError
        except Exception:
            SafetyViolationError = None  # type: ignore
        if SafetyViolationError is not None and isinstance(e, SafetyViolationError):
            print(
                f"[Pipeline {pid}] Safety scan blocked generation. "
                f"source={e.source} matched={e.matched_terms}"
            )
            user_msg = (
                "Generation aborted: the input contained content involving "
                f"minors in a prohibited context (matched terms: "
                f"{', '.join(e.matched_terms)}). The system refuses to "
                f"generate this category of content. Please revise your "
                f"concept to use only adult characters (18+)."
            )
            _update_pipeline(
                pid, status="failed", error=user_msg,
                _completed_at=time.time(),
                progress={"current": 0, "total": 0,
                          "message": "Generation aborted (safety policy)",
                          "step": 0, "total_steps": 0},
            )
            _save_pipeline_state(pid)
            return
        traceback.print_exc()
        # Tag with OOM info if applicable so the UI can surface the
        # OOM recovery banner. detect_oom returns None for non-OOM
        # failures, in which case oom_info stays absent.
        _oom_info = None
        try:
            from services.oom_detect import detect_oom
            import wgp as _wgp_mod
            _coef = float(_wgp_mod.server_config.get("vram_safety_coefficient", 0.80))
            _oom_info = detect_oom(e, _coef)
        except Exception:
            pass  # Never fail a failure handler
        # Preserve the last completed planning/render counters. Resetting them
        # to 0/0 made a post-planning assembly error look as if the hours of
        # completed LLM work had vanished, even though its checkpoint remained
        # safely resumable on disk.
        with _pipeline_lock:
            failed_progress = copy.deepcopy(
                (_pipelines.get(pid) or {}).get("progress") or {}
            )
        failed_progress.update({
            "message": f"Error: {e}",
            "step": 0,
            "total_steps": 0,
        })
        failed_progress.setdefault("current", 0)
        failed_progress.setdefault("total", 0)
        _update_pipeline(
            pid,
            status="failed",
            error=str(e),
            oom_info=_oom_info,
            _completed_at=time.time(),
            progress=failed_progress,
        )
        _save_pipeline_state(pid)  # Save on failure too
    finally:
        captured_error_log = False
        with _pipeline_lock:
            record = _pipelines.get(pid)
            finished_stream = bool(record and record.get("llm_streaming"))
            if record:
                # The synchronous planning call has exited, including on a
                # contract failure. A stale True made failed runs appear busy
                # indefinitely and prevented clean test/queue recovery.
                record["llm_streaming"] = False
                passes = record.get("_llm_passes") or []
                if passes and not record.get("_llm_log"):
                    # A failed planner never reaches the normal log capture.
                    # Retain completed calls so its repairs remain inspectable.
                    last = passes[-1]
                    record_params = record.get("params") or {}
                    record["_llm_log"] = {
                        "provider": record_params.get("llm_provider", "local"),
                        "model_id": record_params.get("llm_model_id", ""),
                        "passes": copy.deepcopy(passes),
                        "system_prompt": last.get("system_prompt", ""),
                        "response_text": last.get("response_text", ""),
                        "thinking_text": last.get("thinking_text"),
                        "generation_metrics": copy.deepcopy(last.get("generation_metrics", {})),
                        "incomplete": True,
                    }
                    captured_error_log = True
            current = _pipeline_threads.get(pid)
            if current is threading.current_thread():
                _pipeline_threads.pop(pid, None)
        if finished_stream or captured_error_log:
            _save_pipeline_state(pid)


def _wait_for_resume(pid: str, poll_interval: float = 1.0):
    """Block until pipeline is resumed, cancelled, or removed."""
    while True:
        with _pipeline_lock:
            p = _pipelines.get(pid)
            if not p:
                return
            if p["status"] != "paused":
                return
        time.sleep(poll_interval)


def _wait_for_gpu(pid: str, poll_interval: float = 2.0):
    """Block until no generation jobs are actively running on GPU.

    Checks both _gen_lock availability and active job statuses.
    Returns False if pipeline was cancelled while waiting.
    """
    _update_pipeline(pid, progress={
        "current": 0, "total": 1,
        "message": "Waiting for GPU (generation queue)...",
        "step": 0, "total_steps": 0,
    })

    while True:
        if _pipelines.get(pid, {}).get("status") == "cancelled":
            return False

        # Check if any jobs are currently running
        active_jobs = [j for j in _jobs.values()
                       if j.get("status") in ("queued", "running")]
        if not active_jobs:
            return True

        time.sleep(poll_interval)


# ── Planning Phase ──────────────────────────────────────────────────────

def _ensure_llm_loaded(params: dict):
    """Load/reload LLM if needed. Shared between legacy and new planning."""
    from services import llm_service

    from services.studio_enhancement import current_settings
    services_cfg = current_settings(_wgp.server_config.get("services", {}) if _wgp else {})
    desired_device = params.get("llm_device") or services_cfg.get("llm_device", "cpu")
    desired_provider = params.get("llm_provider") or services_cfg.get("llm_provider", "local")
    desired_model = params.get("llm_model_id") or llm_service.provider_model_id(desired_provider, services_cfg)
    if desired_provider == "local":
        desired_device = llm_service.local_model_device(desired_model, desired_device)
    desired_remote_url = llm_service.provider_base_url(desired_provider, services_cfg)
    desired_api_key = llm_service.provider_api_key(
        desired_provider,
        services_cfg,
    )

    # Free GPU memory before running a local CUDA LLM. Director planning
    # fires right after image edits / audio analysis: memory profiles keep
    # the last generation model resident, and torch's caching allocator
    # holds whatever Whisper / the vocal separator reserved — none of it
    # available to the llama-server SUBPROCESS. The server then loads its
    # weights fine but aborts (CUDA OOM → connection reset by peer) when
    # the vision encode spikes during the first planning request; the
    # identical request verified fine on a free GPU. Guarded by _gen_lock
    # so an active generation is never released mid-run; wgp reloads the
    # gen model transparently on its next job (reload_needed).
    if desired_provider == "local" and desired_device == "cuda" and _wgp is not None:
        acquired = _gen_lock.acquire(blocking=False) if _gen_lock is not None else True
        if acquired:
            try:
                if getattr(_wgp, "wan_model", None) is not None:
                    print("[Pipeline] Releasing generation model VRAM before LLM planning")
                    _wgp.release_model()
                else:
                    import gc
                    import torch
                    if torch.cuda.is_available():
                        gc.collect()
                        torch.cuda.empty_cache()
            except Exception as e:
                print(f"[Pipeline] Pre-LLM VRAM release skipped: {e}")
            finally:
                if _gen_lock is not None:
                    _gen_lock.release()
        else:
            print("[Pipeline] Generation in progress — skipping pre-LLM VRAM release")

    # The loader compares the complete recipe, including experimental MTP.
    # Keep an identical writer resident; apply changed settings on the next
    # planning load rather than interrupting a request when settings are saved.
    llm_service.load_model(
        model_id=desired_model, device=desired_device, provider=desired_provider,
        remote_url=desired_remote_url, api_key=desired_api_key,
        mtp_acceleration=services_cfg.get("llm_mtp_acceleration") is True,
    )


def _capture_llm_pass(pid: str, pass_name: str):
    """Capture the current LLM state as a pass and append to the pipeline's log.

    Captures both system_prompt AND user_prompt so the Director Dashboard
    can render the full LLM input. Previously the dashboard only stored
    system_prompt, which made it look like the user's story description
    was missing from Pass 1's input — but it was always being sent as
    a separate user message; the dashboard just wasn't capturing it.
    """
    try:
        from services import llm_service
        pass_entry = {
            "pass": pass_name,
            "system_prompt": getattr(llm_service, '_last_system_prompt', '') or '',
            "user_prompt": getattr(llm_service, '_last_user_prompt', '') or '',
            "response_text": getattr(llm_service, '_stream_buffer', '') or '',
            "thinking_text": getattr(llm_service, '_last_thinking_text', None),
            "generation_metrics": dict(
                getattr(llm_service, '_last_generation_metrics', {}) or {}
            ),
        }
        with _pipeline_lock:
            p = _pipelines.get(pid)
            if p:
                passes = p.get("_llm_passes", [])
                passes.append(pass_entry)
                p["_llm_passes"] = passes
    except Exception:
        pass


def _run_planning(pid: str, params: dict, pipeline_type: str):
    """Run LLM planning and return (clip_plans, planned_clips).

    Uses the new DirectorOrchestrator when use_director_v2 flag is set,
    otherwise falls back to legacy llm_service calls.
    """
    _ensure_llm_loaded(params)

    # Default v2 — see launch.py services-config comment for rationale.
    # The params dict is built from servicesConfig in the frontend, so
    # this default only fires for direct API callers that didn't pass
    # the flag at all. Keeping it consistent with the services-config
    # default here so the legacy path isn't accidentally hit.
    use_v2 = params.get("use_director_v2", True)
    execution_profile = _director_video_execution_profile(params)
    if execution_profile.get("is_minimax_h3") and not use_v2:
        # The legacy planner only understands generic 20-second rolling
        # windows. H3 needs the native-shot planner so its dialogue and action
        # are written against the effective one-pass limit.
        print(
            f"[Pipeline {pid}] MiniMax H3 requires Director v2 native-shot "
            "planning; ignoring the legacy Director toggle for this run."
        )
        use_v2 = True

    if use_v2:
        return _run_planning_v2(pid, params, pipeline_type)
    else:
        return _run_planning_legacy(pid, params, pipeline_type)


def _director_shot_timing_fields(shot) -> dict:
    """Keep authored and fitted shot durations distinct in pipeline state."""
    metadata = getattr(shot, "metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    return {
        "_director_duration_sec": getattr(shot, "duration_sec", None),
        "_director_authored_duration_sec": metadata.get(
            "_director_authored_duration_sec"
        ),
    }


def _run_planning_v2(pid: str, params: dict, pipeline_type: str):
    """New architecture: DirectorOrchestrator with planners + renderers."""
    from services import llm_service
    from services.director.orchestrator import DirectorOrchestrator, DirectorFlags

    # Build feature flags from params
    flags_dict = params.get("director_flags", {})
    flags = DirectorFlags.from_dict(flags_dict) if flags_dict else DirectorFlags()

    # Wrap LLM functions to capture each pass for the dashboard log
    _pass_counter = [0]
    def _logged_generate(*args, **kwargs):
        request = dict(kwargs)
        if isinstance(request.get("json_schema"), dict):
            request["json_schema"] = _extend_director_title_card_schema(
                request["json_schema"]
            )
        result = llm_service.generate(*args, **request)
        _pass_counter[0] += 1
        _capture_llm_pass(pid, f"generate_{_pass_counter[0]}")
        return result

    def _logged_streaming(*args, **kwargs):
        request = dict(kwargs)
        if isinstance(request.get("json_schema"), dict):
            request["json_schema"] = _extend_director_title_card_schema(
                request["json_schema"]
            )
        result = llm_service.generate_streaming(*args, **request)
        _pass_counter[0] += 1
        _capture_llm_pass(pid, f"streaming_{_pass_counter[0]}")
        return result

    def _planning_progress(event: dict) -> None:
        """Surface bounded long-form progress without changing UI contracts."""

        if not isinstance(event, dict):
            return
        _update_pipeline(
            pid,
            phase="planning",
            llm_streaming=True,
            progress={
                "current": max(0, int(event.get("current") or 0)),
                "total": max(0, int(event.get("total") or 0)),
                "message": str(
                    event.get("message") or "Planning with LLM..."
                ),
                "step": 0,
                "total_steps": 0,
                "planning_stage": str(event.get("stage") or "planning"),
                "chapter": event.get("chapter"),
                "chapter_count": event.get("chapter_count"),
                "sequence": event.get("sequence"),
                "sequence_count": event.get("sequence_count"),
            },
        )

    def _planning_checkpoint(checkpoint: dict) -> None:
        if not isinstance(checkpoint, dict):
            return
        _update_pipeline(
            pid,
            _planning_checkpoint=copy.deepcopy(checkpoint),
        )
        _save_pipeline_state(pid)

    def _planning_cancelled() -> bool:
        with _pipeline_lock:
            return (
                (_pipelines.get(pid) or {}).get("status") == "cancelled"
            )

    # Create orchestrator with logged LLM functions
    director = DirectorOrchestrator(
        llm_generate=_logged_generate,
        llm_generate_streaming=_logged_streaming,
        flags=flags,
    )

    # Map pipeline_type to skill_type
    skill_map = {
        "music_video": "music_video",
        "short_film_audio": "short_film",
        "short_film_story": "short_film",
        "podcast": "podcast",
        "viral_video": "viral_video",
    }
    skill_type = skill_map.get(pipeline_type, "music_video")

    # Build planner kwargs
    scene_description = params.get("scene_description", "")
    from services.director.reference_inputs import planning_reference_inputs, VISUAL_IDENTITY_GUIDANCE
    visual_inputs = planning_reference_inputs(params)
    reference_image_path = visual_inputs["reference_image_path"]
    planned_clips = params.get("planned_clips", [])

    # Ordinary projects use saved settings; bounded evaluation may scope its
    # writer and content mode without changing the installation's preferences.
    from services.studio_enhancement import current_settings
    services_cfg = current_settings(_wgp.server_config.get("services", {}) if _wgp else {})
    nsfw = services_cfg.get("nsfw_mode", False)
    # Multi-shot LoRA mode — passes through to Pass 2 so it can emit
    # storyboard-format video_prompts for medium-length shots. See
    # the toggle's comment in launch.py for behavior details.
    multishot_lora_mode = services_cfg.get("director_multishot_lora_mode", False)

    seamless = params.get("seamless", True)
    selected_video_model = params.get("video_model", "")
    try:
        selected_video_def = (
            _wgp.get_model_def(selected_video_model)
            if _wgp and selected_video_model
            else None
        ) or {}
    except Exception:
        selected_video_def = {}
    selected_video_strategy = video_strategy(selected_video_def)
    effective_max_frames = _director_effective_max_frames(
        params, selected_video_def,
    )
    ltx25_max_frames = _music_video_max_shot_frames(
        params,
        selected_video_def,
        pipeline_type=pipeline_type,
    )

    # Audio-analysis workflows arrive with a coarse clip timeline before the
    # LLM writes prompts. For bounded H3 and LTX-2.5 music-video lip sync,
    # divide that timeline now so the LLM receives the exact number and
    # duration of native shots. Splitting after prompt generation forced one
    # long action/dialogue description across multiple runtime windows and
    # made later windows repeat, improvise, or drift away from the vocal.
    if (
        pipeline_type != "short_film_story"
        and (
            selected_video_strategy in {BOUNDED_START_END, OMNI_REFERENCE}
            or ltx25_max_frames is not None
        )
        and planned_clips
    ):
        placeholder_plans = [
            {"video_prompt": "", "image_prompt": ""}
            for _ in planned_clips
        ]
        original_planning_count = len(planned_clips)
        planning_max_frames = (
            ltx25_max_frames
            if ltx25_max_frames is not None
            else effective_max_frames
        )
        _, planned_clips = adapt_bounded_timeline(
            placeholder_plans,
            planned_clips,
            fps=float(selected_video_def.get("fps") or 24),
            minimum_frames=int(
                selected_video_def.get("frames_minimum") or 1
            ),
            maximum_frames=planning_max_frames,
            frame_step=int(selected_video_def.get("frames_steps") or 1),
            cover_source_duration=pipeline_type == "music_video",
        )
        params["planned_clips"] = planned_clips
        print(
            f"[Pipeline {pid}] Pre-segmented {original_planning_count} "
            f"audio timeline item(s) into {len(planned_clips)} "
            f"hardware-safe native shot(s) before prompt planning "
            f"(max {planning_max_frames} frames)."
        )
    # Pass video_model and image_model to every planner so Pass 2 can
    # route its prompt guides correctly. Previously these only flowed
    # into polish_block construction (when polish_mode was on); now the
    # planner gets them unconditionally so it can pick the right
    # dialect-aware guide files (ltx2_shot_breakdown.md for LTX-2,
    # flux_image_edit_pass2.md for Flux.2 Klein, etc.).
    with _pipeline_lock:
        planning_checkpoint = copy.deepcopy(
            (_pipelines.get(pid) or {}).get("_planning_checkpoint") or {}
        )
    planner_kwargs = {
        "reference_image_path": reference_image_path,
        "speaker_mappings": params.get("speaker_mappings"),
        "characters": params.get("characters", []),
        "nsfw": nsfw,
        "seamless": seamless,
        "video_model": params.get("video_model", ""),
        "image_model": params.get("image_model", ""),
        "shot_image_policy": _director_effective_shot_image_policy(params),
        "multishot_lora_mode": multishot_lora_mode,
        "_planning_progress_callback": _planning_progress,
        "_planning_checkpoint_callback": _planning_checkpoint,
        "_planning_cancelled_callback": _planning_cancelled,
        "_planning_checkpoint": planning_checkpoint,
    }

    if pipeline_type == "short_film_story":
        native_bounded = selected_video_strategy in {
            BOUNDED_START_END,
            OMNI_REFERENCE,
        }
        planner_kwargs.update({
            "story_description": scene_description,
            "target_duration": params.get("target_duration", 60),
            "target_scenes": params.get("target_scenes"),
            "narrative_mode": params.get("narrative_mode", False),
            "fps": (
                selected_video_def.get("fps", 24)
                if native_bounded else params.get("fps", 16)
            ),
            "frames_steps": (
                selected_video_def.get("frames_steps", 17)
                if native_bounded else params.get("frames_steps", 8)
            ),
            "frames_minimum": (
                selected_video_def.get("frames_minimum", 124)
                if native_bounded else params.get("frames_minimum", 41)
            ),
            "frames_maximum": (
                effective_max_frames
                if native_bounded else None
            ),
        })
    elif pipeline_type == "short_film_audio":
        planner_kwargs.update({
            "clips": planned_clips,
            "story_description": scene_description,
            "audio_path": params.get("audio_path"),
            "lyrics": params.get("lyrics"),
        })
    elif pipeline_type in ("podcast", "viral_video"):
        planner_kwargs.update({
            "clips": planned_clips if planned_clips else None,
            "transcript": params.get("lyrics"),
            "audio_path": params.get("audio_path"),
            "concept": scene_description,
            "visual_style": params.get("visual_style", ""),
            "target_duration": params.get("target_duration", 30),
            "platform": params.get("platform", "general"),
            "style": params.get("style", "cinematic"),
        })
    else:
        # Music video
        planner_kwargs.update({
            "clips": planned_clips,
            "scene_description": scene_description,
            "lyrics": params.get("lyrics"),
            "bpm": params.get("bpm", 120),
            "audio_vocals_path": params.get("audio_vocals_path"),
            "use_lyrics_context": params.get("use_lyrics_context") is True,
            "minimax_h3_references": (
                params.get("minimax_h3_references") if selected_video_strategy == OMNI_REFERENCE else None
            ),
        })

    # Inject LoRA guides + model dialect guides into the planner only for
    # the full/light_guide inject modes (legacy paths). Default mode
    # "third_pass" deliberately skips this. Architectures that need a
    # separate dialect rewrite receive it after planning; native H3 keeps its
    # dedicated Pass 2 output and proceeds directly to deterministic preflight.
    polish_mode = services_cfg.get("director_prompt_polish", "third_pass")
    if polish_mode in ("full_guide", "light_guide"):
        from services.director.prompt_polish import build_polish_block
        guide_mode = "full" if polish_mode == "full_guide" else "light"
        video_model = params.get("video_model", "")
        image_model = params.get("image_model", "")
        video_loras = (params.get("video_loras") or {}).get("activated_loras", [])
        image_loras = (params.get("image_loras") or {}).get("activated_loras", [])
        polish_block = build_polish_block(
            video_model, image_model, guide_mode, video_loras=video_loras, image_loras=image_loras,
            has_image_references=bool(
                reference_image_path or params.get("character_ref_paths") or params.get("location_ref_paths")
            ),
        )
        if polish_block:
            planner_kwargs["polish_block"] = polish_block
            print(f"[Pipeline {pid}] Injected {guide_mode} polish block ({len(polish_block)} chars)")

    # Reuse Studio's adaptive craft rules during planning, not as another
    # whole-film rewrite. This also applies when optional prompt polish is off.
    from services.director.writing_contract import director_writing_contract, DIRECTOR_WRITING_VERSION
    source_brief = "\n".join(str(params.get(key) or "") for key in
                             ("scene_description", "story", "screenplay", "concept"))
    writing_contract = director_writing_contract(
        source_brief, source_song=pipeline_type == "music_video",
        source_audio=bool(params.get("audio_path")),
        nsfw=bool(services_cfg.get("nsfw_mode", False)),
    )
    from services.director.guide_loader import load_guide as _load_director_guide
    title_card_guide = _load_director_guide("title_cards.md")
    title_card_guide += (
        "\n\nPROJECT TITLE-CARD CAPABILITIES:\n"
        f"- Pipeline type: {pipeline_type}.\n"
        f"- Source audio attached: {bool(params.get('audio_path'))}.\n"
        f"- Seamless requested: {bool(seamless)}.\n"
        "- For a source-audio or Seamless project, suggest opening/end cards "
        "only; do not suggest intertitles.\n"
    )
    planner_kwargs["polish_block"] = "\n\n".join(filter(None, [
        planner_kwargs.get("polish_block", ""), writing_contract,
        title_card_guide,
        VISUAL_IDENTITY_GUIDANCE if any(visual_inputs[key] for key in (
            "reference_image_path", "character_ref_paths", "location_ref_paths",
        )) else "",
    ]))
    params["_director_writing_version"] = DIRECTOR_WRITING_VERSION

    # Also pass character/location ref labels and paths for image prompt rules
    planner_kwargs.update(visual_inputs)

    # Plan
    print(f"[Pipeline {pid}] Planning with DirectorOrchestrator (skill={skill_type})...")
    plan = director.plan(skill_type, **planner_kwargs)

    # User-authored metadata takes precedence. Planner suggestions are kept
    # detached from shots and treated as advisory by the native render path.
    if "title_cards" not in params or params.get("title_cards") is None:
        params["title_cards"] = copy.deepcopy(
            getattr(plan, "title_cards", None) or []
        )
        params["_director_title_cards_advisory"] = True

    # Store the production plan in pipeline state for later reference
    _update_pipeline(pid, production_plan=plan.to_dict())

    # Render only the prompt families this saved workflow will consume.  In
    # prompt-only/direct-reference H3 projects the planner already writes a
    # complete video prompt, and asking the image renderer to synthesize an
    # unused still prompt both wastes work and leaks misleading image cards
    # into Director chat.
    has_reference = bool(reference_image_path)
    render_prompt_type = (
        "both"
        if shot_images_required(_director_effective_shot_image_policy(params))
        else "video"
    )
    rendered = director.render_plan(
        plan,
        prompt_type=render_prompt_type,
        has_reference=has_reference,
    )
    clip_plans = director.plan_to_clip_plans(rendered)

    # Build planned_clips from shot data (for story mode which creates clips)
    if pipeline_type == "short_film_story":
        cumulative = 0.0
        # Get FPS from model definition for accurate frame count
        fps = params.get("fps", 16)
        try:
            vm = params.get("video_model", "")
            md = _wgp.get_model_def(vm) if vm else None
            if md and md.get("fps"):
                fps = md["fps"]
        except Exception:
            pass
        new_clips = []
        for shot in plan.shots:
            duration_frames = shot.metadata.get("duration_frames") if shot.metadata else int(shot.duration_sec * fps)
            new_clips.append({
                "start": cumulative,
                "end": cumulative + shot.duration_sec,
                "duration_sec": shot.duration_sec,
                "duration_frames": duration_frames,
                "label": shot.narrative_role or shot.scene_type or "scene",
                "beat_count": 0,
            })
            cumulative += shot.duration_sec
        planned_clips = new_clips

    # Normalize
    if clip_plans and isinstance(clip_plans[0], str):
        clip_plans = [{"video_prompt": p, "image_prompt": ""} for p in clip_plans]

    # Preserve the planner's shot-state contract on both parallel structures.
    # Prompt-only H3 needs this after third-pass polish, and FL2VA uses the
    # explicit extend_previous marker to decide whether a true final frame may
    # become the next shot's start frame.  Ordinary same-scene cuts remain
    # independent even when they share wardrobe and blocking continuity.
    from services.enhance_guides import model_architecture

    video_architecture = model_architecture(str(params.get("video_model") or "")).lower()
    is_h3_model = video_architecture.startswith("minimax_h3")
    h3_model_family = (
        "ref2va" if video_architecture.startswith("minimax_h3_ref2va") else "base"
    )
    h3_initial_prompt_mode = (
        "ref2va"
        if h3_model_family == "ref2va"
        else "i2va"
        if shot_images_required(_director_effective_shot_image_policy(params))
        else "t2va"
    )
    for index, shot in enumerate(plan.shots):
        metadata = getattr(shot, "metadata", None) or {}
        continuity_group = str(metadata.get("continuity_group") or "").strip()
        closing_blocking = str(
            metadata.get("closing_blocking")
            or getattr(shot, "ending_beat", "")
            or ""
        ).strip()
        shot_state = {
            "_director_continuity_strategy": getattr(
                shot, "continuity_strategy", "independent"
            ),
            "_director_continuity_group": continuity_group,
            "_director_opening_blocking": getattr(
                shot, "spatial_setup", ""
            ),
            "_director_closing_blocking": closing_blocking,
            # Style is explicit per shot so the compiler can apply it to the
            # complete frame without expanding the project-wide story brief.
            "_director_visual_style": str(
                getattr(shot, "visual_style", "") or ""
            ).strip(),
            # Retain the structured H3 speech contract through prompt polish,
            # persistence, resume, and Dashboard reruns. The final preflight
            # compiler uses these fields as the authoritative dialogue source.
            "_director_dialogue_beats": [
                (
                    beat.to_dict()
                    if callable(getattr(beat, "to_dict", None))
                    else dict(beat)
                    if isinstance(beat, dict)
                    else dict(vars(beat))
                )
                for beat in (getattr(shot, "dialogue_beats", None) or [])
            ],
            "_director_subjects_on_screen": [
                (
                    subject.to_dict()
                    if callable(getattr(subject, "to_dict", None))
                    else dict(subject)
                    if isinstance(subject, dict)
                    else dict(vars(subject))
                )
                for subject in (
                    getattr(shot, "subjects_on_screen", None) or []
                )
            ],
            **_director_shot_timing_fields(shot),
            "_director_music_arc": metadata.get("_director_music_arc"),
        }
        if is_h3_model:
            audio_plan = getattr(shot, "audio_plan", None)
            shot_state.update({
                # Keep the planner's audiovisual description immutable. The
                # final compiler may run once for review and again after the
                # actual start/end/reference assets are known.
                "_director_h3_source_prompt": (
                    clip_plans[index].get("video_prompt", "")
                    if index < len(clip_plans) else ""
                ),
                "_director_h3_prompt_mode": h3_initial_prompt_mode,
                "_director_h3_model_family": h3_model_family,
                "_director_project_context": scene_description,
                "_director_environment": getattr(shot, "environment", ""),
                "_director_audio_policy": metadata.get("_director_audio_policy") or director_audio_policy(scene_description),
                "_director_dialogue_manifest_authoritative": True,
                "_director_source_contract": metadata.get("_director_source_contract"),
                "_director_music_narrative": metadata.get("_director_music_narrative"),
                "_director_source_event_ids": metadata.get("source_event_ids"),
                "_director_physical_state": metadata.get("physical_state"),
                "_director_audio_plan": (
                    audio_plan.to_dict()
                    if callable(getattr(audio_plan, "to_dict", None))
                    else dict(audio_plan)
                    if isinstance(audio_plan, dict)
                    else {}
                ),
            })
        if index < len(clip_plans):
            clip_plans[index].update(shot_state)
        if index < len(planned_clips):
            planned_clips[index].update(shot_state)

    if selected_video_strategy in {BOUNDED_START_END, OMNI_REFERENCE}:
        clip_plans = apply_independent_shot_context(
            clip_plans,
            scene_description=scene_description,
            shots=plan.shots,
        )

    # Debug: log shot structure
    for idx, cp in enumerate(clip_plans):
        kf_count = len(cp.get("keyframe_prompts", []) or [])
        wc = cp.get("window_count", 1)
        pc = planned_clips[idx] if idx < len(planned_clips) else {}
        dur = pc.get("duration_sec", pc.get("duration_frames", "?"))
        print(f"[Pipeline] Shot {idx+1}: duration={dur}s, windows={wc}, keyframes={kf_count}, prompt_len={len(cp.get('video_prompt',''))}")

    return clip_plans, planned_clips


def _run_planning_legacy(pid: str, params: dict, pipeline_type: str):
    """Legacy planning: direct calls to llm_service functions."""
    from services import llm_service

    scene_description = params.get("scene_description", "")
    reference_image_path = params.get("reference_image_path")
    speaker_mappings = params.get("speaker_mappings", [])
    characters = params.get("characters", [])
    audio_path = params.get("audio_path")
    planned_clips = params.get("planned_clips", [])
    fps = params.get("fps", 16)
    frames_steps = params.get("frames_steps", 8)
    frames_minimum = params.get("frames_minimum", 41)
    prompt_type = (
        "both"
        if shot_images_required(_director_effective_shot_image_policy(params))
        else "video"
    )

    if pipeline_type == "short_film_story":
        # Path C: Full story-based planning
        target_duration = params.get("target_duration", 60)
        narrative_mode = params.get("narrative_mode", False)

        result = llm_service.plan_short_film_from_story(
            story_description=scene_description,
            characters=characters,
            reference_image_path=reference_image_path,
            target_duration=target_duration,
            narrative_mode=narrative_mode,
            fps=fps,
            frames_steps=frames_steps,
            frames_minimum=frames_minimum,
        )
        planned_clips = result.get("clips", [])
        clip_plans = result.get("clip_plans", [])

    elif pipeline_type == "short_film_audio":
        # Path B: Short film with uploaded dialogue audio
        result = llm_service.plan_short_film_prompts(
            clips=planned_clips,
            scene_description=scene_description,
            lyrics=params.get("lyrics", ""),
            reference_image_path=reference_image_path,
            speaker_mappings=speaker_mappings,
            characters=characters,
            prompt_type=prompt_type,
        )
        clip_plans = result if isinstance(result, list) else result.get("clip_plans", [])

    else:
        # Music video flow
        result = llm_service.plan_clip_prompts_and_images(
            clips=planned_clips,
            scene_description=scene_description,
            lyrics=params.get("lyrics", ""),
            bpm=params.get("bpm"),
            reference_image_path=reference_image_path,
            speaker_mappings=speaker_mappings,
            prompt_type=prompt_type,
        )
        clip_plans = result if isinstance(result, list) else result.get("clip_plans", [])

    # Normalize clip_plans to list of dicts
    if clip_plans and isinstance(clip_plans[0], str):
        clip_plans = [{"video_prompt": p, "image_prompt": ""} for p in clip_plans]

    return clip_plans, planned_clips


# ── Image Generation Phase ──────────────────────────────────────────────

def _run_image_generation(pid: str, params: dict, clip_plans: list[dict], out_dir: str = None, workspace: str = None) -> tuple[list[str], list[list[str]]]:
    """Generate start images and keyframe images per clip.

    Returns:
        (clip_images, clip_keyframes) where:
        - clip_images[i] = start image filename for clip i
        - clip_keyframes[i] = list of keyframe image filenames for clip i (may be empty)
    """
    _validate_director_models(params, stages=("image",))
    ref_image_path = params.get("reference_image_path")
    character_ref_paths = params.get("character_ref_paths", []) or []
    location_ref_paths = params.get("location_ref_paths", []) or []
    image_model = params.get("image_model") or "flux2_klein_9b"
    image_params = params.get("image_params", {})
    image_loras = params.get("image_loras", {})
    video_model = params.get("video_model") or "ltx2_22B_distilled_1_1"
    supports_frame_injection = _director_supports_frame_injection(video_model)

    # Diagnostic-only log: report what the frontend sent so a future
    # "I selected N LoRAs but only K were applied" report has data we
    # can correlate against the [LoRA] Loading line wgp prints.
    _activated_in = list(image_loras.get("activated_loras", []) or [])
    _mults_in = image_loras.get("loras_multipliers", "") or ""
    if _activated_in:
        print(
            f"[Pipeline {pid}] Image LoRAs received: {len(_activated_in)} | "
            f"model={image_model} | "
            f"names={[os.path.basename(n) for n in _activated_in]} | "
            f"multipliers={_mults_in!r}"
        )

    # ── Filter image LoRAs to those that exist in the image model's dir ──
    # The frontend's DirectorLoraSelector filters available LoRAs by
    # model directory, but `savedLoraPerMode.image` persists across
    # sessions and can hold stale activations from a previous model
    # selection (e.g. an LTX-2 LoRA name that's never been in the
    # flux2_klein_9b/ directory). Without this filter, wgp.validate_task
    # rejects the entire task with "The following Loras files are missing
    # or invalid: [...]" and image gen never starts.
    #
    # This is a file-EXISTENCE check only — no architecture detection,
    # no dim peeking. Just: is the .safetensors actually in the right
    # directory? If not, drop it with a clear warning so the user knows
    # to re-select their image LoRAs for the active model.
    try:
        if _activated_in:
            try:
                _lora_dir = _wgp.get_lora_dir(image_model)
            except Exception:
                _lora_dir = ""
            if _lora_dir and os.path.isdir(_lora_dir):
                _existing = {
                    f for f in os.listdir(_lora_dir)
                    if f.lower().endswith((".safetensors", ".sft"))
                }
                _mult_tokens = _mults_in.split()
                _kept: list[str] = []
                _kept_mults: list[str] = []
                _skipped: list[str] = []
                for _idx, _name in enumerate(_activated_in):
                    _basename = os.path.basename(_name)
                    if _basename in _existing:
                        _kept.append(_name)
                        if _idx < len(_mult_tokens):
                            _kept_mults.append(_mult_tokens[_idx])
                    else:
                        _skipped.append(_basename)
                if _skipped:
                    _warn = (
                        f"Skipped {len(_skipped)} image LoRA(s) not present in "
                        f"{os.path.basename(_lora_dir)}/: {_skipped}. These were "
                        f"likely activated when a different image model was selected, "
                        f"and the saved selection persisted across sessions. Re-select "
                        f"the LoRAs you want for {image_model} in the Director image "
                        f"LoRA panel to clear the stale entries."
                    )
                    print(f"[Pipeline {pid}] {_warn}")
                    _existing_warnings = _pipelines.get(pid, {}).get("lora_warnings", []) or []
                    _update_pipeline(pid, lora_warnings=[*_existing_warnings, _warn])
                _activated_in = _kept
                _mults_in = " ".join(_kept_mults)
                image_loras = {
                    "activated_loras": _activated_in,
                    "loras_multipliers": _mults_in,
                }
                print(
                    f"[Pipeline {pid}] Image LoRAs after existence filter: "
                    f"{len(_kept)} kept, {len(_skipped)} skipped"
                )
    except Exception as _e:
        print(f"[Pipeline {pid}] LoRA file-existence filter skipped: {_e}")

    resolution = image_params.get("resolution", "1280x720")
    steps = image_params.get("num_inference_steps", 8)
    guidance = image_params.get("guidance_scale", 1)
    spatial_upsampling = params.get("image_spatial_upsampling", "")
    film_grain_intensity = params.get("image_film_grain_intensity", 0)
    film_grain_saturation = params.get("image_film_grain_saturation", 0.5)

    if not out_dir:
        out_dir = _wgp.save_path

    # Resume and Dashboard repairs can carry a generated anchor even though
    # the user-facing reference path is intentionally still empty.
    if not (ref_image_path and os.path.isfile(ref_image_path)):
        generated_anchor = params.get(
            "generated_reference_image_filename", "",
        )
        if (
            generated_anchor
            and os.path.basename(generated_anchor) == generated_anchor
        ):
            generated_anchor_path = os.path.join(out_dir, generated_anchor)
            if os.path.isfile(generated_anchor_path):
                ref_image_path = generated_anchor_path

    # Build full refs list: main scene + character refs + location refs. Keep
    # character and location refs separate so a generated identity anchor can
    # use the former without allowing location imagery to dominate the cast.
    valid_character_refs = [
        p for p in character_ref_paths if p and os.path.isfile(p)
    ]
    valid_location_refs = [
        p for p in location_ref_paths if p and os.path.isfile(p)
    ]
    extra_refs = valid_character_refs + valid_location_refs
    print(f"[Pipeline {pid}] Image refs: main={ref_image_path}, chars={len(character_ref_paths)}, locs={len(location_ref_paths)}, extra_valid={len(extra_refs)}")

    # Count total images to generate (start images + keyframes)
    total_images = len(clip_plans)
    planned_keyframes = sum(
        len(plan.get("keyframe_prompts", []) or [])
        for plan in clip_plans
    )
    if supports_frame_injection:
        total_images += planned_keyframes
    elif planned_keyframes:
        print(
            f"[Pipeline {pid}] {video_model} does not support injected "
            f"keyframes; skipping {planned_keyframes} intermediate image(s) "
            "and using each shot's start frame only.",
        )

    clip_images: list[str] = []
    clip_keyframes: list[list[str]] = []
    image_count = 0

    # Reference art-style lock: the exact lead sentence validated to hold
    # Klein to a stylized medium. Applied to EVERY image prompt (start
    # images, keyframes, anchor) at generation time — after polish, and
    # regardless of whether the planner remembered to name the medium.
    _style_prefix = _style_prefix_for(params.get("_reference_style") or "")

    def _gen_image(
        prompt: str,
        source_ref: str,
        include_extra_refs: bool = True,
        supplemental_refs: Optional[list[str]] = None,
    ) -> str:
        """Generate a single image using source_ref + optional extra refs."""
        nonlocal image_count
        _pre_strip = prompt
        prompt = _strip_motion_effects(prompt or "")
        if prompt != _pre_strip:
            print(f"[Pipeline {pid}] Stripped motion-effect language from image prompt")
        if _style_prefix and not prompt.lower().startswith("maintain the same"):
            prompt = _style_prefix + prompt
        all_refs = []
        seen_refs = set()
        selected_extra_refs = (
            extra_refs if supplemental_refs is None else supplemental_refs
        )
        for candidate in [source_ref] + (
            selected_extra_refs if include_extra_refs else []
        ):
            if not candidate or not os.path.isfile(candidate):
                continue
            resolved = os.path.normcase(os.path.realpath(candidate))
            if resolved in seen_refs:
                continue
            seen_refs.add(resolved)
            all_refs.append(candidate)
        all_refs = _limit_director_image_refs(
            image_model,
            all_refs,
            pid=pid,
        )
        print(f"[Pipeline {pid}] _gen_image: {len(all_refs)} refs: {[os.path.basename(r) for r in all_refs]}")
        gen_params: dict = {
            "model_type": image_model,
            "prompt": prompt,
            "image_refs": all_refs,
            "image_mode": 1,
            "image_prompt_type": "",
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "video_prompt_type": _director_image_prompt_type(image_model, all_refs),
            "resolution": resolution,
            "seed": -1,
            "settings_version": 2.52,
            "generation_mode": "image",
            "repeat_generation": 1,
            "negative_prompt": "",
            "video_length": 1,
            "activated_loras": image_loras.get("activated_loras", []),
            "loras_multipliers": image_loras.get("loras_multipliers", ""),
            "_director_pipeline_id": pid,
        }
        if spatial_upsampling:
            gen_params["spatial_upsampling"] = spatial_upsampling
        if film_grain_intensity > 0:
            gen_params["film_grain_intensity"] = film_grain_intensity
            gen_params["film_grain_saturation"] = film_grain_saturation

        output_files = _submit_and_wait(gen_params, timeout_s=600, workspace=workspace, out_dir=out_dir)
        if not output_files or not output_files[0]:
            raise RuntimeError(
                "Image generation completed without a recorded output."
            )
        image_count += 1
        return output_files[0]

    # If no reference image was provided, generate a single establishing /
    # "anchor" image from the scene description and adopt it as the shared
    # reference, so every clip's start image keeps a consistent look instead of
    # each being generated independently with no visual through-line.
    if not (ref_image_path and os.path.isfile(ref_image_path)):
        scene_desc = (params.get("scene_description") or "").strip()
        first_shot_prompt = (
            clip_plans[0].get("image_prompt", "") if clip_plans else ""
        ).strip()
        anchor_subject = first_shot_prompt or scene_desc or (
            "cinematic establishing shot"
        )
        anchor_prompt = (
            "Create a definitive cinematic character anchor for visual "
            "continuity. Clearly establish the recurring subject or people, "
            "especially faces, hair, wardrobe, body attributes, and overall "
            f"design. {anchor_subject}"
        )
        character_profiles = []
        for character in params.get("characters", []) or []:
            if not isinstance(character, dict):
                continue
            name = str(
                character.get("name")
                or character.get("display_name")
                or ""
            ).strip()
            description = str(
                character.get("description")
                or character.get("physical_description")
                or character.get("visual_description")
                or ""
            ).strip()
            wardrobe = str(character.get("wardrobe") or "").strip()
            profile = ": ".join(part for part in (name, description) if part)
            if wardrobe:
                profile = f"{profile}; wardrobe: {wardrobe}" if profile else wardrobe
            if profile:
                character_profiles.append(profile)
        if character_profiles:
            anchor_prompt += (
                " Recurring character profiles: "
                + " | ".join(character_profiles)
                + "."
            )
        if valid_character_refs:
            anchor_prompt += (
                " Use the provided character reference image(s) as the "
                "definitive identity and appearance source."
            )
        if scene_desc and scene_desc.lower() not in anchor_subject.lower():
            anchor_prompt += f" Project concept: {scene_desc}"
        total_images += 1
        _update_pipeline(pid, progress={
            "current": 0,
            "total": total_images,
            "message": "Generating establishing image",
            "step": 0, "total_steps": 0,
        })
        print(f"[Pipeline {pid}] No reference image — generating establishing/anchor image first.")
        anchor_file = _gen_image(
            anchor_prompt,
            "",
            supplemental_refs=valid_character_refs,
        )
        anchor_path = os.path.realpath(os.path.join(out_dir, anchor_file))
        output_root = os.path.realpath(os.path.abspath(out_dir))
        if (
            os.path.normcase(os.path.dirname(anchor_path))
                != os.path.normcase(output_root)
            or not os.path.isfile(anchor_path)
        ):
            raise RuntimeError(
                "The generated Director anchor could not be found in the "
                "pipeline output directory; video generation was not started."
            )
        ref_image_path = anchor_path
        params["generated_reference_image_filename"] = anchor_file
        _update_pipeline(
            pid, generated_reference_image_filename=anchor_file,
        )
        print(f"[Pipeline {pid}] Adopted establishing image as shared reference: {anchor_file}")

    for i, plan in enumerate(clip_plans):
        if _pipelines[pid]["status"] == "cancelled":
            return clip_images, clip_keyframes

        # ── Determine image source: original reference or previous scene's output ──
        image_source = plan.get("image_source", "original")
        source_ref = ref_image_path  # default: user's original reference

        if image_source == "previous" and i > 0 and clip_images[i - 1]:
            prev_img_path = os.path.join(out_dir, clip_images[i - 1])
            if os.path.isfile(prev_img_path):
                source_ref = prev_img_path
                print(f"[Pipeline {pid}] Shot {i+1}: using previous scene output as source ({clip_images[i-1]})")

        _update_pipeline(pid, progress={
            "current": image_count,
            "total": total_images,
            "message": f"Shot {i + 1}: generating start image ({image_source})",
            "step": 0, "total_steps": 0,
        })

        prompt = plan.get("image_prompt", "")
        ref_exists = os.path.isfile(source_ref) if source_ref else False
        print(f"[Pipeline {pid}] Shot {i+1} start image: source={image_source}, ref={source_ref} (exists={ref_exists}), prompt='{prompt[:60]}...'")

        img_t0 = time.time()
        try:
            if image_source == "previous" and source_ref != ref_image_path:
                # Dual reference: previous scene output as primary + original reference for character identity
                # _gen_image puts source_ref first, then extra_refs (which includes character/location refs).
                # We temporarily prepend the original ref to extra_refs so the model sees both.
                saved_extras = extra_refs[:]
                extra_refs.insert(0, ref_image_path)
                start_img = _gen_image(prompt, source_ref, include_extra_refs=True)
                extra_refs[:] = saved_extras  # restore
            else:
                start_img = _gen_image(prompt, ref_image_path)
            clip_images.append(start_img)
        except _GenerationTimeoutError:
            raise
        except Exception as e:
            print(f"[Pipeline {pid}] Shot {i+1} start image failed: {e}")
            clip_images.append("")
        # Record per-clip image timing
        timings = _pipelines.get(pid, {}).get("_clip_timings", {})
        timings[f"image_{i}"] = round(time.time() - img_t0, 2)
        _update_pipeline(pid, _clip_timings=timings)

        # ── Generate keyframes (chained from previous output) ──
        keyframe_prompts = (
            plan.get("keyframe_prompts", []) or []
        ) if supports_frame_injection else []
        shot_keyframes: list[str] = []
        clip_keyframes.append(shot_keyframes)
        # Record the start image before attempting optional keyframes. A
        # timeout in a later image job must not erase an already saved input.
        _update_pipeline(pid, clip_images=list(clip_images), _clip_keyframes=copy.deepcopy(clip_keyframes))
        _save_pipeline_state(pid)

        if keyframe_prompts and clip_images[-1]:
            # Chain: each keyframe edits from the previous image
            chain_ref = os.path.join(out_dir, clip_images[-1])  # start from the start image

            for ki, kf_prompt in enumerate(keyframe_prompts):
                if _pipelines[pid]["status"] == "cancelled":
                    break

                # Ensure kf_prompt is a string (LLM may return dicts or other types)
                if isinstance(kf_prompt, dict):
                    kf_prompt = kf_prompt.get("prompt", kf_prompt.get("image_prompt", str(kf_prompt)))
                elif not isinstance(kf_prompt, str):
                    kf_prompt = str(kf_prompt)
                if not kf_prompt or not kf_prompt.strip():
                    continue

                _update_pipeline(pid, progress={
                    "current": image_count,
                    "total": total_images,
                    "message": f"Shot {i + 1}: keyframe {ki + 1}/{len(keyframe_prompts)}",
                    "step": 0, "total_steps": 0,
                })

                print(f"[Pipeline {pid}] Shot {i+1} keyframe {ki+1}: chain_ref='{os.path.basename(chain_ref)}', prompt='{str(kf_prompt)[:60]}...'")

                try:
                    kf_img = _gen_image(kf_prompt, chain_ref)
                    shot_keyframes.append(kf_img)
                    # Chain: next keyframe edits from this one
                    if kf_img:
                        chain_ref = os.path.join(out_dir, kf_img)
                except _GenerationTimeoutError:
                    raise
                except Exception as e:
                    print(f"[Pipeline {pid}] Shot {i+1} keyframe {ki+1} failed: {e}")
                    shot_keyframes.append("")
                _update_pipeline(pid, _clip_keyframes=copy.deepcopy(clip_keyframes))
                _save_pipeline_state(pid)

    _update_pipeline(pid, progress={
        "current": total_images,
        "total": total_images,
        "message": "All images generated",
        "step": 0, "total_steps": 0,
    })

    return clip_images, clip_keyframes


# ── Video Generation Phase ──────────────────────────────────────────────

def _apply_h3_music_audio_contract(video_model: str, clip_plans: list[dict], params: dict) -> None:
    """The uploaded song supplies H3 music-video vocals, including on reruns.

    Planner-authored transcript tags cannot request a second generated voice.
    Keep explicitly user-scripted lines as transcript/timing metadata. The
    compiler removes generated-vocal tags because the exact source track
    supplies the sound; it does not synthesize extra speech over that track.
    """
    from services.enhance_guides import model_architecture

    if (
        not model_architecture(video_model).lower().startswith("minimax_h3")
        or params.get("pipeline_type", "music_video") != "music_video"
        or not str(params.get("audio_path") or "").strip()
    ):
        return
    from services.h3_story_ledger import extract_locked_dialogue

    # Only the user's scene brief (or explicit rerun edit), never an AI shot
    # draft, supplies authored transcript metadata alongside the source track.
    scene_script = extract_locked_dialogue(str(params.get("scene_description") or ""))
    for plan in clip_plans:
        user_edited = bool(plan.get("_director_prompt_user_edited"))
        user_script = (
            extract_locked_dialogue(str(plan.get("_director_h3_source_prompt") or plan.get("video_prompt") or ""))
            if user_edited else scene_script
        )
        plan["_director_audio_plan"] = {
            **(plan.get("_director_audio_plan") or {}),
            "mode": "audio_driven" if user_script else "music_driven",
        }
        if not user_script:
            plan["_director_dialogue_beats"] = []
        elif user_edited:
            # A reviewed shot edit deliberately clears the old AI speech
            # cache. Recover only this shot's newly supplied exact lines.
            plan["_director_dialogue_beats"] = [
                {"speaker_id": line.get("speaker", ""), "spoken_text": line["text"]}
                for line in user_script
            ]


def _preflight_h3_director_prompts(
    video_model: str,
    clip_plans: list[dict],
    *,
    pid: str = "",
    prompt_modes: Optional[list[str]] = None,
    durations: Optional[list[float]] = None,
    reference_manifests: Optional[list[list[dict]]] = None,
) -> list[dict]:
    """Compile official H3 Context-IR and validate it before GPU work."""

    from services.enhance_guides import model_architecture

    architecture = model_architecture(video_model).lower()
    if not architecture.startswith("minimax_h3"):
        return clip_plans
    from services.director.h3_dialogue import compile_h3_clip_plans

    if (
        prompt_modes is None
        and architecture.startswith("minimax_h3_ref2va")
    ):
        prompt_modes = ["ref2va"] * len(clip_plans)

    compile_h3_clip_plans(
        clip_plans,
        prompt_modes=prompt_modes,
        durations=durations,
        reference_manifests=reference_manifests,
    )
    from services.director.music_narrative import music_narrative_row_issue
    from services.director.music_review import music_visual_reset_issue
    from services.director.h3_dialogue import validate_final_h3_subject_bindings
    for plan in clip_plans:
        binding_issues = validate_final_h3_subject_bindings(plan.get("video_prompt", ""))
        if binding_issues:
            raise ValueError("Final H3 identity preflight failed: " + "; ".join(binding_issues))
        arc = plan.get("_director_music_arc")
        if isinstance(arc, dict) and not plan.get("_director_prompt_user_edited"):
            reset_issue = music_visual_reset_issue(plan.get("video_prompt"), arc.get("source_brief"))
            if reset_issue:
                raise ValueError("Music-video visual preflight failed: " + reset_issue)
        narrative = plan.get("_director_music_narrative")
        if not isinstance(narrative, dict) or not narrative.get("contract"):
            continue
        issue = music_narrative_row_issue(
            {"video_prompt": plan.get("video_prompt", ""),
             "source_event_ids": narrative.get("source_event_ids", [])},
            contract=narrative["contract"],
            allocation=narrative.get("allocation", []),
            index=narrative["index"],
        )
        if issue:
            raise ValueError(f"Music-video story-action preflight failed: {issue}")
    label = f"[Pipeline {pid}]" if pid else "[Pipeline]"
    dialogue_count = sum(
        str(plan.get("video_prompt") or "").lower().count("<d>")
        for plan in clip_plans
    )
    print(
        f"{label} H3 prompt preflight passed for {len(clip_plans)} "
        f"shot(s), {dialogue_count} canonical dialogue line(s), official "
        "Context-IR field order verified."
    )
    return clip_plans


def _run_video_generation(pid: str, params: dict, clip_plans: list[dict],
                          planned_clips: list[dict], clip_images: list[str],
                          clip_keyframes: Optional[list[list[str]]] = None,
                          out_dir: str = None, workspace: str = None) -> list[str]:
    """Generate multi-clip video with optional keyframe injection. Returns list of output filenames."""
    _validate_director_models(params, stages=("video",))
    video_model = params.get("video_model") or "ltx2_22B_distilled_1_1"
    _apply_h3_music_audio_contract(video_model, clip_plans, params)
    _preflight_h3_director_prompts(video_model, clip_plans, pid=pid)
    video_params = params.get("video_params", {})
    video_loras = params.get("video_loras", {})
    # Mirror of the image-LoRA file-existence filter — see _run_image_generation
    # for the rationale. Filter video_loras to those actually present in
    # video_model's LoRA directory so a stale activation from a different
    # video model doesn't crash wgp validation upfront.
    try:
        _vid_activated = list(video_loras.get("activated_loras", []) or [])
        _vid_mults = video_loras.get("loras_multipliers", "") or ""
        if _vid_activated:
            print(
                f"[Pipeline {pid}] Video LoRAs received: {len(_vid_activated)} | "
                f"model={video_model} | "
                f"names={[os.path.basename(n) for n in _vid_activated]} | "
                f"multipliers={_vid_mults!r}"
            )
            try:
                _vid_lora_dir = _wgp.get_lora_dir(video_model)
            except Exception:
                _vid_lora_dir = ""
            if _vid_lora_dir and os.path.isdir(_vid_lora_dir):
                _vid_existing = {
                    f for f in os.listdir(_vid_lora_dir)
                    if f.lower().endswith((".safetensors", ".sft"))
                }
                _vid_mult_tokens = _vid_mults.split()
                _vid_kept: list[str] = []
                _vid_kept_mults: list[str] = []
                _vid_skipped: list[str] = []
                for _idx, _name in enumerate(_vid_activated):
                    _basename = os.path.basename(_name)
                    if _basename in _vid_existing:
                        _vid_kept.append(_name)
                        if _idx < len(_vid_mult_tokens):
                            _vid_kept_mults.append(_vid_mult_tokens[_idx])
                    else:
                        _vid_skipped.append(_basename)
                if _vid_skipped:
                    _warn = (
                        f"Skipped {len(_vid_skipped)} video LoRA(s) not present in "
                        f"{os.path.basename(_vid_lora_dir)}/: {_vid_skipped}. These "
                        f"were likely activated when a different video model was "
                        f"selected. Re-select your video LoRAs for {video_model}."
                    )
                    print(f"[Pipeline {pid}] {_warn}")
                    _exw = _pipelines.get(pid, {}).get("lora_warnings", []) or []
                    _update_pipeline(pid, lora_warnings=[*_exw, _warn])
                video_loras = {
                    "activated_loras": _vid_kept,
                    "loras_multipliers": " ".join(_vid_kept_mults),
                }
                print(
                    f"[Pipeline {pid}] Video LoRAs after existence filter: "
                    f"{len(_vid_kept)} kept, {len(_vid_skipped)} skipped"
                )
    except Exception as _e:
        print(f"[Pipeline {pid}] Video LoRA file-existence filter skipped: {_e}")

    audio_path = params.get("audio_path")
    seamless = params.get("seamless", True)
    pipeline_type = params.get("pipeline_type", "music_video")
    # Get FPS from model definition (reliable) — don't trust frontend default of 16
    fps = params.get("fps", 16)
    model_def = {}
    try:
        model_def = _wgp.get_model_def(video_model) or {}
        if model_def and model_def.get("fps"):
            fps = model_def["fps"]
    except Exception:
        pass
    _normalize_director_media_strengths(params, model_def=model_def)
    video_params = dict(params.get("video_params") or {})
    director_strategy = video_strategy(model_def)
    execution_profile = _director_video_execution_profile(params)
    shot_image_policy = _director_effective_shot_image_policy(params)
    uses_shot_images = _uses_recorded_shot_images(params, shot_image_policy)
    is_minimax_h3 = str(
        model_def.get("architecture") or video_model
    ).lower().startswith("minimax_h3")
    h3_first_last_seamless = bool(
        seamless
        and is_minimax_h3
        and director_strategy == BOUNDED_START_END
        and supports_director_seamless(model_def)
    )
    if not supports_director_seamless(model_def):
        seamless = False
    print(
        f"[Pipeline] Video gen: fps={fps}, video_model={video_model}, "
        f"strategy={director_strategy}, shot_images={shot_image_policy}"
    )

    resolution = (
        execution_profile.get("normalized_resolution")
        or video_params.get("resolution", "1280x720")
    )
    steps = video_params.get("num_inference_steps", 8)
    guidance = video_params.get("guidance_scale", 1)
    spatial_upsampling = params.get("video_spatial_upsampling", "")
    film_grain_intensity = params.get("video_film_grain_intensity", 0)
    film_grain_saturation = params.get("video_film_grain_saturation", 0.5)
    self_refiner = params.get("video_self_refiner", 0)

    if not out_dir:
        out_dir = _wgp.save_path

    # Quantize helper
    try:
        _min_f, _fs, _latent = _wgp.get_model_min_frames_and_step(video_model)
    except Exception:
        _min_f, _fs, _latent = 17, 8, 8

    def _quantize_frames(cf):
        return max((cf - 1) // _latent * _latent + 1, _min_f)

    native_window_frames = _director_native_window_frames(
        video_model,
        model_def,
        fps=fps,
        min_frames=_min_f,
        latent_size=_latent,
    )
    supports_frame_injection = bool(model_def.get("custom_frames_injection"))

    # ── SEAMLESS MODE: one continuous rolling window generation ──────
    # Instead of separate per-clip jobs, build ONE generation that looks like
    # Studio mode: rolling windows with per-window prompts + keyframe injection.
    if seamless:
        window_prompts_all = []  # One prompt per rolling window
        timeline_prompt_spans = []  # (start frame, end frame, prompt)
        keyframe_images = []     # All keyframe images in order
        keyframe_frame_positions = []  # Absolute frame numbers (1-indexed for wgp parser)

        # Track cumulative frame position as we go through scenes
        cumulative_frames = 0

        for i, plan in enumerate(clip_plans):
            pc = planned_clips[i] if i < len(planned_clips) else {}
            dur_sec = pc.get("duration_sec", pc.get("end", 0) - pc.get("start", 0))
            if dur_sec <= 0:
                dur_sec = 20
            scene_frames = round(dur_sec * fps)

            wp = plan.get("window_prompts") or []
            wp = [w.get("prompt", w.get("text", str(w))) if isinstance(w, dict) else str(w) for w in wp]
            vp = str(plan.get("video_prompt", "") or "").strip()
            span_prompt = vp or " ".join(item.strip() for item in wp if item.strip())
            if span_prompt:
                timeline_prompt_spans.append(
                    (cumulative_frames, cumulative_frames + scene_frames, span_prompt)
                )
            if len(wp) > 1 and not h3_first_last_seamless:
                for w_prompt in wp:
                    window_prompts_all.append(w_prompt)
            else:
                if span_prompt:
                    window_prompts_all.append(span_prompt)

            # Mid-scene keyframes from the LLM (injected at mid-point of this scene)
            if uses_shot_images and clip_keyframes and i < len(clip_keyframes):
                kf_list = clip_keyframes[i]
                if kf_list:
                    # Distribute mid-scene keyframes evenly across the scene
                    num_kf = len(kf_list)
                    for ki, kf_file in enumerate(kf_list):
                        if kf_file:
                            kf_path = os.path.join(out_dir, kf_file)
                            if os.path.isfile(kf_path):
                                # Position: evenly spaced within the scene
                                kf_pos = cumulative_frames + int(scene_frames * (ki + 1) / (num_kf + 1))
                                keyframe_images.append(kf_path)
                                keyframe_frame_positions.append(kf_pos + 1)  # 1-indexed for wgp parser

            # Scene boundary keyframe: inject next scene's start image at the end of this scene
            if uses_shot_images and i < len(clip_plans) - 1:
                next_img = clip_images[i + 1] if i + 1 < len(clip_images) else ""
                if next_img:
                    next_path = os.path.join(out_dir, next_img)
                    if os.path.isfile(next_path):
                        boundary_frame = cumulative_frames + scene_frames
                        keyframe_images.append(next_path)
                        keyframe_frame_positions.append(boundary_frame)  # 1-indexed (approx)

            cumulative_frames += scene_frames

        if h3_first_last_seamless:
            # H3 aligns each native pass independently and trims the joined
            # tail to the exact requested duration. Quantizing the complete
            # timeline to the generic latent*n+1 lattice would add or remove
            # story time before H3 ever sees it.
            total_frames = max(1, cumulative_frames)
            sliding_window_frames = int(
                execution_profile.get("effective_max_frames")
                or model_def.get("frames_maximum")
                or native_window_frames
                or _min_f
            )
            overlap_default = (
                model_def.get("sliding_window_defaults", {}) or {}
            ).get("overlap_default", 18)
            requested_overlap = video_params.get(
                "sliding_window_overlap", overlap_default,
            )
            from models.minimax_h3.minimax_h3_handler import (
                normalize_h3_overlap_frames,
            )

            seamless_overlap_frames = normalize_h3_overlap_frames(
                requested_overlap,
                window_frames=sliding_window_frames,
            )
            h3_boundaries = compute_h3_window_boundaries(
                total_frames,
                sliding_window_frames,
                fps=fps,
                overlap_frames=seamless_overlap_frames,
            )
            mapped_prompts = []
            for boundary in h3_boundaries:
                start = int(boundary["start_frame"])
                end = int(boundary["end_frame"])
                if timeline_prompt_spans:
                    # Select the planned beat owning most of the output that
                    # this pass commits. This keeps one explicit local prompt
                    # per actual H3 pass and prevents the complete screenplay
                    # from replaying in every continuation window.
                    _, _, selected = max(
                        timeline_prompt_spans,
                        key=lambda span: max(
                            0, min(end, span[1]) - max(start, span[0])
                        ),
                    )
                else:
                    selected = window_prompts_all[-1] if window_prompts_all else ""
                mapped_prompts.append(selected)
            window_prompts_all = mapped_prompts
        else:
            total_frames = _quantize_frames(cumulative_frames)
            sliding_window_frames = (
                native_window_frames
                if native_window_frames is not None
                else _quantize_frames(round(20 * fps))
            )

        # First scene's start image.  ``prompt_only`` disables Director's
        # image-generation stage; it must not discard an opening image that
        # the user explicitly uploaded for a Seamless run.
        first_start = ""
        if uses_shot_images and clip_images and clip_images[0]:
            first_path = os.path.join(out_dir, clip_images[0])
            if os.path.isfile(first_path):
                first_start = first_path
        elif not uses_shot_images:
            uploaded_start = str(params.get("reference_image_path") or "").strip()
            if uploaded_start and os.path.isfile(uploaded_start):
                first_start = uploaded_start
                print(
                    f"[Pipeline {pid}] Seamless start anchored to uploaded "
                    f"main image: {uploaded_start}"
                )

        window_prompts_all = _apply_ltx25_music_video_sync_contract(
            window_prompts_all,
            video_model=video_model,
            model_def=model_def,
            pipeline_type=pipeline_type,
            audio_path=audio_path,
        )
        if any(
            _LTX25_MUSIC_VIDEO_SYNC_CONTRACT in prompt
            for prompt in window_prompts_all
        ):
            print(
                f"[Pipeline {pid}] LTX-2.5 source-audio lip-sync contract "
                "applied to seamless prompts."
            )
        prompt_text = "\n".join(window_prompts_all)

        print(f"[Pipeline {pid}] Seamless mode: {len(window_prompts_all)} windows, "
              f"{len(keyframe_images)} keyframes at frames {keyframe_frame_positions}, "
              f"{total_frames} total frames ({total_frames/fps:.1f}s)")

    # ── STANDARD MODE: separate per-clip generation ─────────────────
    else:
        prompts = []
        image_start_paths = []
        image_end_paths = []
        per_clip_frames = []
        per_clip_prompt_modes = []
        has_sliding_window = False
        h3_timing_repaired = False
        music_cap = _music_video_max_shot_frames(params, model_def, pipeline_type=pipeline_type)
        bounded_director = director_strategy in {
            BOUNDED_START_END,
            OMNI_REFERENCE,
        } or music_cap is not None
        bounded_minimum = int(model_def.get("frames_minimum") or _min_f)
        bounded_maximum = int(
            execution_profile.get("effective_max_frames")
            or model_def.get("frames_maximum")
            or bounded_minimum
        )
        if music_cap is not None:
            bounded_maximum = music_cap
        bounded_step = int(model_def.get("frames_steps") or _fs or 1)

        for i, plan in enumerate(clip_plans):
            wp = plan.get("window_prompts") or []
            wp = [w.get("prompt", w.get("text", str(w))) if isinstance(w, dict) else str(w) for w in wp]
            if len(wp) > 1:
                prompts.append("\n".join(wp))
                per_clip_prompt_modes.append(1)
            else:
                vp = plan.get("video_prompt", "")
                pc = planned_clips[i] if i < len(planned_clips) else {}
                dur = pc.get("duration_sec", pc.get("end", 0) - pc.get("start", 0))
                if dur > 32 and vp:
                    print(f"[Pipeline] WARNING: Clip {i+1} is {dur:.0f}s but has no window_prompts")
                prompts.append(vp)
                per_clip_prompt_modes.append(0)

            img_file = (
                clip_images[i]
                if uses_shot_images and i < len(clip_images)
                else ""
            )
            if img_file:
                img_path = os.path.join(out_dir, img_file)
                image_start_paths.append(img_path if os.path.isfile(img_path) else "")
            else:
                image_start_paths.append("")

            pc = planned_clips[i] if i < len(planned_clips) else {}
            end_path = ""
            if (
                uses_shot_images
                and director_strategy == BOUNDED_START_END
                and i + 1 < len(clip_plans)
                and pc.get("music_timing_version") != 1
            ):
                next_pc = planned_clips[i + 1] if i + 1 < len(planned_clips) else {}
                if _director_same_logical_scene(plan, pc, clip_plans[i + 1], next_pc):
                    next_file = clip_images[i + 1] if i + 1 < len(clip_images) else ""
                    candidate = os.path.join(out_dir, next_file) if next_file else ""
                    if candidate and os.path.isfile(candidate):
                        end_path = candidate
            image_end_paths.append(end_path)

            if bounded_director:
                try:
                    clip_frames = int(
                        pc.get("duration_frames")
                        or plan.get("_director_generation_frames")
                        or 0
                    )
                except (TypeError, ValueError):
                    clip_frames = 0
                if clip_frames <= 0:
                    duration = pc.get("duration_sec") or (
                        pc.get("end", 0) - pc.get("start", 0)
                    )
                    clip_frames = round(float(duration or 0) * fps)
                if not is_minimax_h3 and not (
                    bounded_minimum <= clip_frames <= bounded_maximum
                    and (clip_frames - bounded_minimum)
                    % max(1, bounded_step) == 0
                ):
                    raise RuntimeError(
                        f"Director shot {i + 1} has {clip_frames} frames, outside "
                        f"{video_model}'s native {bounded_minimum}-{bounded_maximum} "
                        f"frame lattice (step {bounded_step}). Re-plan the project "
                        "before generation."
                    )
                if not is_minimax_h3:
                    validate_director_execution_frames(
                        execution_profile,
                        clip_frames,
                        label=f"Director shot {i + 1}",
                    )
                per_clip_frames.append(clip_frames)
                continue

            window_prompts = plan.get("window_prompts", []) or []
            window_count = plan.get("window_count", 1) or 1
            if len(window_prompts) > 1 and window_count <= 1:
                window_count = len(window_prompts)
            has_keyframes = (
                supports_frame_injection
                and bool(plan.get("keyframe_prompts"))
            )
            num_keyframes = len(plan.get("keyframe_prompts", []) or [])

            if window_count > 1 or has_keyframes:
                shot_duration = pc.get("duration_sec", pc.get("end", 0) - pc.get("start", 0))
                if shot_duration <= 0:
                    shot_duration = 20 * max(window_count, num_keyframes + 1)
                clip_frames = max(round(shot_duration * fps), round(5 * fps))
                per_clip_frames.append(clip_frames)
                has_sliding_window = True
            else:
                # SECONDS are the fps-agnostic ground truth. planned_clips
                # from plan_clip_structure carry start/end (+duration_frames)
                # but NO duration_sec — the old `get("duration_sec", 0)`
                # fell straight through to duration_frames, which the
                # frontend may have had computed at the WRONG model's fps
                # (modelOptions belongs to the Studio-selected model, e.g.
                # ACE-Step right after generating the track → fps 16). A
                # 26s clip became 26x16=416 frames, rendered at LTX-2's 25
                # fps = 16.6s — every music-video clip silently shortened
                # by 16/25.
                dur_sec = pc.get("duration_sec") or (pc.get("end", 0) - pc.get("start", 0))
                clip_frames = round(dur_sec * fps) if dur_sec > 0 else pc.get("duration_frames", round(20 * fps))
                if clip_frames > round(32 * fps):
                    has_sliding_window = True
                per_clip_frames.append(max(clip_frames, round(5 * fps)))

        if is_minimax_h3 and bounded_director:
            from models.minimax_h3.minimax_h3_handler import (
                normalize_h3_clip_frame_schedule,
            )

            requested_h3_schedule = list(per_clip_frames)
            if any(frames > bounded_maximum for frames in requested_h3_schedule):
                raise RuntimeError(
                    "This saved Director plan contains shots longer than the selected "
                    "model limit. Open & Edit the project and generate a new revision "
                    "to split the shots while preserving the full soundtrack."
                )
            per_clip_frames = normalize_h3_clip_frame_schedule(
                requested_h3_schedule,
                minimum_frames=bounded_minimum,
                maximum_frames=bounded_maximum,
                frame_step=bounded_step,
            )
            h3_timing_repaired = per_clip_frames != requested_h3_schedule
            if h3_timing_repaired:
                print(
                    f"[Pipeline {pid}] Repaired Director H3 frame schedule "
                    f"before queueing: {requested_h3_schedule} -> "
                    f"{per_clip_frames}."
                )
            for clip_index, frame_count in enumerate(per_clip_frames):
                validate_director_execution_frames(
                    execution_profile,
                    frame_count,
                    label=f"Director shot {clip_index + 1}",
                )

        if h3_timing_repaired:
            # Keep uploaded-audio/video slicing and every later Dashboard
            # repair on the same continuous timeline as the repaired frame
            # schedule. Carried residual rounding prevents each small lattice
            # adjustment from accumulating into A/V drift across the project.
            try:
                timeline_cursor = float(
                    (planned_clips[0] if planned_clips else {}).get("start")
                    or 0.0
                )
            except (TypeError, ValueError):
                timeline_cursor = 0.0
            for clip_index, frame_count in enumerate(per_clip_frames):
                if clip_index >= len(planned_clips):
                    break
                duration_sec = frame_count / float(fps)
                planned_clip = planned_clips[clip_index]
                planned_clip.update({
                    "start": timeline_cursor,
                    "end": timeline_cursor + duration_sec,
                    "duration_sec": duration_sec,
                    "duration_frames": frame_count,
                })
                if clip_index < len(clip_plans):
                    clip_plans[clip_index]["_director_generation_frames"] = (
                        frame_count
                    )
                    clip_plans[clip_index]["_director_duration_sec"] = (
                        duration_sec
                    )
                timeline_cursor += duration_sec
            params["planned_clips"] = planned_clips
            _update_pipeline(
                pid,
                _planned_clips=planned_clips,
                clip_plans=clip_plans,
            )

        # Quantize to the model's (latent*n + 1) frame lattice WITHOUT letting
        # the error compound. Floor-snapping each clip independently lost 0-7
        # frames per clip (an 8s clip = 200 frames @25fps floors to 193 —
        # exactly the "7 frames short" the user measured), while the song
        # plays on at true time — so cuts drifted off the planned musical
        # break points by seconds near the end of a song. Instead, round each
        # clip to the NEAREST valid length and carry the residual into the
        # next clip: every cumulative boundary stays within half a latent
        # step (±4 frames ≈ 0.16s) of the planned beat, forever.
        if director_strategy == ROLLING_WINDOW and not bounded_director:
            per_clip_frames = _quantize_clip_frame_schedule(
                per_clip_frames, _min_f, _latent,
            )
        total_frames = sum(per_clip_frames)
        max_clip_frames = max(per_clip_frames) if per_clip_frames else round(5 * fps)
        # LTX-2 has been user-validated with a single expanded window for
        # ordinary shots up to Director's ~32s planning cap. Other eligible
        # story models must stay on their own native/trained window length;
        # forcing a Wan/Ovi/LongCat model into an LTX-sized window can OOM or
        # severely degrade it. The task engine still publishes only the final
        # cumulative output for each clip after rolling-window generation.
        if director_strategy != ROLLING_WINDOW:
            sliding_window_frames = max_clip_frames
        elif native_window_frames is None:
            sliding_window_frames = (
                round(20 * fps) if has_sliding_window
                else max_clip_frames + _latent + 1
            )
        elif supports_frame_injection and not has_sliding_window:
            sliding_window_frames = max_clip_frames + _latent + 1
        else:
            sliding_window_frames = native_window_frames

        for ci, cf in enumerate(per_clip_frames):
            wp_count = len((clip_plans[ci].get("window_prompts") or []) if ci < len(clip_plans) else [])
            wc = clip_plans[ci].get("window_count", 1) if ci < len(clip_plans) else 1
            print(f"[Pipeline {pid}] Clip {ci+1}: {cf} frames ({cf/fps:.1f}s), windows={wc}, window_prompts={wp_count}")

    # Build audio params
    audio_params: dict = {}
    per_clip_h3_references: list[list[dict]] = []
    audio_start_sec = (
        _audio_timeline_start(planned_clips)
        if pipeline_type != "short_film_story" and audio_path
        else 0.0
    )
    audio_conditioning_path = _ltx25_vocal_conditioning_path(
        params,
        model_def,
        pipeline_type=pipeline_type,
    )
    if director_strategy == OMNI_REFERENCE:
        has_exact_target_audio = bool(
            audio_path and os.path.isfile(audio_path)
        )
        if uses_shot_images and (
            not image_start_paths or not all(image_start_paths)
        ):
            raise RuntimeError(
                "MiniMax H3 Omni Director needs a valid generated composition "
                "image for every shot. Repair the missing start images first."
            )
        if pipeline_type != "short_film_story" and not has_exact_target_audio:
            raise RuntimeError(
                "MiniMax H3 Omni Director needs the uploaded soundtrack or "
                "dialogue audio for this workflow."
            )
        for clip_index, clip_image in enumerate(image_start_paths):
            manifest = _director_h3_reference_manifest(
                params,
                clip_image if uses_shot_images else None,
                out_dir=out_dir,
                # The project soundtrack is target conditioning, not an
                # Omni style/voice reference. WGP slices it for each native
                # task below and H3 freezes those target audio latents. A
                # second copy in the manifest only made H3 synthesize a
                # related, rather than exact, performance.
                drive_audio_path=None,
                clip_plan=clip_plans[clip_index],
            )
            if not any(
                reference.get("type") in {"image", "video"}
                for reference in manifest
            ):
                raise RuntimeError(
                    "MiniMax H3 Omni Director has no valid visual reference. "
                    "Restore an Omni image/video reference, or enable generated "
                    "shot images."
                )
            per_clip_h3_references.append(manifest)
        print(
            f"[Pipeline {pid}] Built {len(per_clip_h3_references)} H3 Omni "
            "shot manifest(s) with explicitly mapped visual and audio roles."
        )
        if has_exact_target_audio:
            # ``D`` is Maestro's internal exact-drive marker. ``A`` keeps
            # WGP's source-audio slicing active; ``D`` tells Ref2VA to place
            # that slice on the target audio timeline (and mux the pristine
            # source) instead of treating it as a creative audio reference.
            audio_params["audio_prompt_type"] = "AD"
            audio_params["audio_guide"] = audio_path
            audio_params["audio_frame_offset"] = round(audio_start_sec * fps)
            audio_scale = params.get("audio_scale")
            if audio_scale is not None:
                audio_params["audio_scale"] = audio_scale
            print(
                f"[Pipeline {pid}] H3 Omni soundtrack locked to the exact "
                "source timeline for per-shot audio-driven generation."
            )
    elif pipeline_type == "short_film_story":
        audio_params["audio_prompt_type"] = ""
    elif audio_path:
        audio_params["audio_prompt_type"] = "A"
        audio_params["audio_guide"] = audio_path
        if audio_conditioning_path:
            audio_params["audio_conditioning_guide"] = (
                audio_conditioning_path
            )
            print(
                f"[Pipeline {pid}] LTX-2.5 visual conditioning uses the "
                "pre-separated vocal stem; final output keeps the original "
                "song."
            )
        # Music analysis may intentionally omit a silent intro. Align model
        # conditioning to the source-audio time represented by video frame 0.
        audio_params["audio_frame_offset"] = round(audio_start_sec * fps)
        audio_scale = params.get("audio_scale")
        if audio_scale is not None:
            audio_params["audio_scale"] = audio_scale

    # ── Build gen_params based on mode ──────────────────────────────
    lora_params = {
        "activated_loras": video_loras.get("activated_loras", []),
        "loras_multipliers": " ".join(
            m.split(";")[0] for m in (video_loras.get("loras_multipliers", "") or "").split(" ") if m
        ),
    }

    if seamless:
        # Seamless: ONE generation job with rolling windows + keyframe injection
        gen_params: dict = {
            "model_type": video_model,
            "prompt": prompt_text,
            "image_mode": 0,
            "multi_prompts_gen_type": 2 if h3_first_last_seamless else 0,
            "image_prompt_type": "S" if first_start else "",
            "video_prompt_type": "",
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "resolution": resolution,
            "video_length": total_frames,
            "sliding_window_size": sliding_window_frames,
            "seed": -1,
            "settings_version": 2.52,
            "generation_mode": "video",
            "repeat_generation": 1,
            "negative_prompt": "",
            "self_refiner_setting": self_refiner,
            "_director_pipeline_id": pid,
            **lora_params,
            **audio_params,
        }
        if first_start:
            gen_params["image_start"] = first_start
        if h3_first_last_seamless:
            gen_params.update({
                "minimax_h3_multi_window": True,
                "h3_window_prompts": list(window_prompts_all),
                "sliding_window_overlap": seamless_overlap_frames,
            })
        # Keyframe injection via image_refs + frames_positions (numeric absolute positions)
        if keyframe_images:
            gen_params["image_refs"] = keyframe_images
            gen_params["frames_positions"] = " ".join(str(p) for p in keyframe_frame_positions)
            existing_vpt = gen_params.get("video_prompt_type", "")
            if "KFI" not in existing_vpt:
                gen_params["video_prompt_type"] = existing_vpt + "KFI"
            print(f"[Pipeline {pid}] Seamless keyframes: {len(keyframe_images)} images at frames {keyframe_frame_positions}")

    else:
        # Standard: separate per-clip generation jobs
        CLIP_SEPARATOR = "\n---CLIP_BOUNDARY---\n"

        has_any_start = any(p for p in image_start_paths)
        has_any_end = any(p for p in image_end_paths)
        if (
            uses_shot_images
            and director_strategy == BOUNDED_START_END
            and (
            not image_start_paths or not all(image_start_paths)
            )
        ):
            raise RuntimeError(
                "MiniMax H3 FL2VA Director needs a valid generated start "
                "image for every shot. Repair the missing start images first."
            )
        if not has_any_start:
            image_start_paths = []
        if not has_any_end:
            image_end_paths = []

        # Prompt-only FL2VA shots may continue from the preceding generated
        # final frame when they are duration-split segments or the planner
        # explicitly marks a literal same-composition continuation. Ordinary
        # editorial cuts remain true T2V shots and do not inherit composition.
        per_clip_continue_from_previous = [False] * len(clip_plans)
        if director_strategy == BOUNDED_START_END and not uses_shot_images:
            for index in range(1, len(clip_plans)):
                previous_clip = (
                    planned_clips[index - 1]
                    if index - 1 < len(planned_clips)
                    else {}
                )
                current_clip = (
                    planned_clips[index]
                    if index < len(planned_clips)
                    else {}
                )
                per_clip_continue_from_previous[index] = (
                    _director_same_logical_scene(
                        clip_plans[index - 1],
                        previous_clip,
                        clip_plans[index],
                        current_clip,
                    )
                )

        if is_minimax_h3:
            final_prompt_modes: list[str] = []
            for index in range(len(clip_plans)):
                if director_strategy == OMNI_REFERENCE:
                    final_prompt_modes.append("ref2va")
                    continue
                has_start = bool(
                    index < len(image_start_paths) and image_start_paths[index]
                ) or bool(per_clip_continue_from_previous[index])
                has_end = bool(
                    index < len(image_end_paths) and image_end_paths[index]
                )
                final_prompt_modes.append(
                    "fl2va" if has_start and has_end
                    else "i2va" if has_start
                    else "l2va" if has_end
                    else "t2va"
                )
            _preflight_h3_director_prompts(
                video_model,
                clip_plans,
                pid=pid,
                prompt_modes=final_prompt_modes,
                durations=[
                    float(planned_clips[i]["duration_sec"])
                    if planned_clips[i].get("music_timing_version") == 1 else frames / fps
                    for i, frames in enumerate(per_clip_frames)
                ],
                reference_manifests=(
                    per_clip_h3_references
                    if director_strategy == OMNI_REFERENCE
                    else None
                ),
            )
            prompts = [str(plan.get("video_prompt") or "") for plan in clip_plans]

        # A planned multi-window clip stores one prompt per line. Apply the
        # LTX-2.5 sync contract to every window independently; ordinary clips
        # keep their full prompt (including harmless paragraph breaks) as one
        # logical prompt.
        contracted_prompts: list[str] = []
        for prompt_index, prompt in enumerate(prompts):
            is_windowed = (
                prompt_index < len(per_clip_prompt_modes)
                and per_clip_prompt_modes[prompt_index] == 1
            )
            prompt_parts = (
                [line for line in str(prompt).splitlines() if line.strip()]
                if is_windowed
                else [prompt]
            )
            contracted_parts = _apply_ltx25_music_video_sync_contract(
                prompt_parts,
                video_model=video_model,
                model_def=model_def,
                pipeline_type=pipeline_type,
                audio_path=audio_path,
            )
            contracted_prompts.append("\n".join(contracted_parts))
        prompts = contracted_prompts
        if any(
            _LTX25_MUSIC_VIDEO_SYNC_CONTRACT in prompt
            for prompt in prompts
        ):
            print(
                f"[Pipeline {pid}] LTX-2.5 source-audio lip-sync contract "
                f"applied to {len(prompts)} shot prompt(s)."
            )
        prompt_text = CLIP_SEPARATOR.join(prompts)

        ipt = (
            ""
            if director_strategy == OMNI_REFERENCE
            else "SE" if has_any_start and has_any_end
            else "S" if has_any_start
            else ""
        )

        gen_params: dict = {
            "model_type": video_model,
            "prompt": prompt_text,
            "image_mode": 0,
            "multi_prompts_gen_type": 3,  # Multi-clip mode
            "image_prompt_type": ipt,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "resolution": resolution,
            "video_length": total_frames,
            "sliding_window_size": sliding_window_frames,
            "per_clip_frames": per_clip_frames,
            "per_clip_prompt_modes": per_clip_prompt_modes,
            "multi_clip_audio_start_sec": audio_start_sec,
            "seed": -1,
            "settings_version": 2.52,
            "generation_mode": "video",
            "repeat_generation": 1,
            "negative_prompt": "",
            "self_refiner_setting": self_refiner,
            "_director_pipeline_id": pid,
            **lora_params,
            **audio_params,
        }
        if has_any_start and director_strategy != OMNI_REFERENCE:
            gen_params["image_start"] = image_start_paths
        if has_any_end:
            gen_params["image_end"] = image_end_paths
        if pipeline_type == "music_video" and planned_clips and all(c.get("music_timing_version") == 1 for c in planned_clips):
            gen_params["per_clip_output_frames"] = [int(c["output_frames"]) for c in planned_clips]
        if any(per_clip_continue_from_previous):
            gen_params["per_clip_continue_from_previous"] = (
                per_clip_continue_from_previous
            )
        if director_strategy == OMNI_REFERENCE:
            gen_params["per_clip_minimax_h3_references"] = per_clip_h3_references
            reference_detail = str(
                params.get("minimax_h3_reference_detail") or "match"
            ).strip().lower()
            gen_params["minimax_h3_reference_detail"] = (
                reference_detail
                if reference_detail in {"match", "max"}
                else "match"
            )
            if has_exact_target_audio and audio_path:
                # Each Ref2VA task receives its exact target slice through
                # audio_guide; the final join also uses the pristine
                # continuous source to avoid audible clip boundaries.
                gen_params["multi_clip_concat_audio"] = audio_path
        # Per-clip keyframe injection
        if supports_frame_injection and clip_keyframes:
            per_clip_kf_paths: list[list[str]] = []
            for i, kf_list in enumerate(clip_keyframes):
                paths = []
                for kf_file in kf_list:
                    if kf_file:
                        kf_path = os.path.join(out_dir, kf_file)
                        if os.path.isfile(kf_path):
                            paths.append(kf_path)
                per_clip_kf_paths.append(paths)
            if any(paths for paths in per_clip_kf_paths):
                gen_params["per_clip_keyframes"] = per_clip_kf_paths
                print(f"[Pipeline {pid}] Keyframe injection: {[len(p) for p in per_clip_kf_paths]} keyframes per clip")

    # Common params
    gen_params["_director_video_strategy"] = director_strategy
    gen_params["_director_shot_image_policy"] = shot_image_policy
    gen_params["input_video_strength"] = video_params.get(
        "input_video_strength", 1.0,
    )
    _apply_director_h3_optimizations(
        gen_params,
        video_params,
        execution_profile,
    )
    voice_ref = params.get("voice_reference")
    if voice_ref and director_strategy != OMNI_REFERENCE:
        gen_params["voice_reference"] = voice_ref
        gen_params["identity_guidance_scale"] = params.get("identity_guidance_scale", 3.0)
        print(f"[Pipeline {pid}] Voice reference: {voice_ref}, identity_scale={gen_params['identity_guidance_scale']}")
    if spatial_upsampling:
        gen_params["spatial_upsampling"] = spatial_upsampling
    if film_grain_intensity > 0:
        gen_params["film_grain_intensity"] = film_grain_intensity
        gen_params["film_grain_saturation"] = film_grain_saturation

    # Track progress by monitoring the generation job
    output_files = _submit_and_wait(
        gen_params,
        timeout_s=7200,
        workspace=workspace,
        out_dir=out_dir,
    )  # Abort only after 2 hours with no observable generation progress.
    return output_files
