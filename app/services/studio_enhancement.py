"""Frozen, resumable enhancement followed by generation in one Studio job."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import socket
import threading
from typing import Callable
from services.enhancement_diagnostics import capture_drafts
from services.generation_details import is_terminal_studio_failure, public_generation_details


_request_context: ContextVar[dict | None] = ContextVar("studio_enhancement", default=None)
_disk_lock = threading.RLock()
SETTING_KEYS = (
    "llm_provider", "llm_model_id", "llm_device", "llm_remote_url", "llm_openai_base_url",
    "llm_mtp_acceleration",
    "enhance_llm_model_id", "enhance_llm_device", "nsfw_mode",
    "enhance_fidelity_retries", "enhance_fidelity_auto_continue",
)


def captured_settings(services: dict) -> dict:
    # Credentials are resolved at execution, never copied into jobs/sidecars.
    defaults = {"llm_provider": "local", "llm_remote_url": "", "llm_device": "cuda",
                "llm_mtp_acceleration": False,
                "enhance_llm_model_id": "", "enhance_llm_device": "cuda", "nsfw_mode": False,
                "enhance_fidelity_retries": 1, "enhance_fidelity_auto_continue": False}
    result = {key: deepcopy(services.get(key, defaults.get(key))) for key in SETTING_KEYS}
    if result["llm_openai_base_url"] is None:
        result["llm_openai_base_url"] = (
            result["llm_remote_url"] if result["llm_provider"] == "openai" else ""
        )
    result["nsfw_mode"] = bool(result["nsfw_mode"])
    result["llm_mtp_acceleration"] = result["llm_mtp_acceleration"] is True
    result["enhance_fidelity_retries"] = fidelity_retry_limit(result)
    result["enhance_fidelity_auto_continue"] = result["enhance_fidelity_auto_continue"] is True
    if result["enhance_llm_model_id"]:
        result.update(llm_model_id=result["enhance_llm_model_id"],
                      llm_device=result["enhance_llm_device"], llm_provider="local", llm_remote_url="")
    return result


def current_settings(services: dict) -> dict:
    context = _request_context.get()
    if context:
        return {
            **services,
            **{key: value for key, value in context["settings"].items() if value is not None},
            # Legacy snapshots predate the experimental toggle and retain
            # ordinary decoding even if the live preference changes later.
            "llm_mtp_acceleration": context["settings"].get("llm_mtp_acceleration") is True,
        }
    return services


def fidelity_retry_limit(settings: dict | None = None) -> int:
    """Repairs after the initial draft; legacy jobs retain the one-repair default."""
    settings = current_settings({}) if settings is None else settings
    value = settings.get("enhance_fidelity_retries", 1)
    return min(5, max(0, value)) if type(value) is int else 1


def check_cancelled() -> None:
    context = _request_context.get()
    if context and context["cancelled"]():
        raise InterruptedError("Prompt enhancement cancelled.")


def is_cancellable() -> bool:
    return _request_context.get() is not None


def record_review_warning(message: str) -> None:
    context = _request_context.get()
    if context and message not in context["warnings"]:
        context["warnings"].append(message)


def enhancement_warnings() -> list[str]:
    context = _request_context.get()
    return list(context["warnings"]) if context else []


def record_continuity_review(review: dict) -> None:
    """Keep advisory diagnostics without turning them into a review gate."""
    context = _request_context.get()
    if context:
        context["continuity_reviews"].append(deepcopy({
            key: review.get(key)
            for key in ("status", "checked", "repaired", "issues", "reference_groups", "state_handoffs", "diagnostic")
        }))


def enhancement_continuity_reviews() -> list[dict]:
    context = _request_context.get()
    return deepcopy(context["continuity_reviews"]) if context else []


def cancellable_lines(response, **kwargs):
    """Keep cancellation responsive even before a server emits its first token.

    Windows can leave a socket read asleep after shutdown(), and close() waits
    on BufferedReader's lock. Isolate only network reads: the job still owns
    its GPU slot until its caller unloads the LLM during cancellation teardown.
    """
    if not is_cancellable():
        yield from response.iter_lines(**kwargs)
        return
    events = Queue(maxsize=32)
    stopped = threading.Event()

    def publish(kind, value=None):
        while not stopped.is_set():
            try:
                events.put((kind, value), timeout=0.1)
                return
            except Full:
                pass

    def read():
        try:
            for line in response.iter_lines(**kwargs):
                if stopped.is_set():
                    break
                publish('line', line)
        except Exception as error:
            publish('error', error)
        finally:
            response.close()
            publish('done')

    reader = threading.Thread(target=read, daemon=True, name='maestro_enhance_stream')
    response._maestro_stream_reader = reader
    reader.start()
    try:
        while True:
            check_cancelled()
            try:
                kind, value = events.get(timeout=0.1)
            except Empty:
                continue
            if kind == 'error':
                raise value
            if kind == 'done':
                break
            yield value
    finally:
        stopped.set()
        if reader.is_alive():
            raw = getattr(response, 'raw', None)
            sock = getattr(getattr(raw, '_connection', None), 'sock', None)
            if sock is None:
                buffered = getattr(getattr(raw, '_fp', None), 'fp', None)
                sock = getattr(getattr(buffered, 'raw', None), '_sock', None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        reader.join(timeout=0.1)


def close_response(response) -> None:
    """The network reader owns close while it may still hold the read lock."""
    reader = getattr(response, '_maestro_stream_reader', None)
    if reader is None or not reader.is_alive():
        response.close()


@contextmanager
def enhancement_context(settings: dict, cancelled: Callable[[], bool], *, drafts=None, on_drafts=None):
    token = _request_context.set({"settings": settings, "cancelled": cancelled,
                                  "warnings": [], "continuity_reviews": []})
    try:
        with capture_drafts(drafts, on_change=on_drafts):
            check_cancelled()
            yield
            check_cancelled()
    finally:
        _request_context.reset(token)


def new_enhancement(params: dict, services: dict) -> dict:
    original = deepcopy(params)
    for key in ("_enhance_on_generation", "_deferred_generation_prepare", "_deferred_prompt_enhance"):
        original.pop(key, None)
    return {
        "version": 1, "state": "pending", "original_prompt": str(params.get("prompt") or ""),
        "original_params": original, "settings": captured_settings(services),
        "enhanced_prompt": None, "warnings": [],
    }


def public_enhancement(record: dict | None, *, summary: bool = False, include_drafts: bool = False) -> dict | None:
    if not record:
        return None
    keys = ["version", "state", "warnings", "error", "continuity_reviews"]
    if not summary:
        keys.extend(["original_prompt", "enhanced_prompt"])
    if include_drafts:
        keys.append("drafts")
    return {key: deepcopy(record.get(key)) for key in keys}


def canonical_h3_enhancement_inputs(prompt: str, references) -> dict:
    """Build writer inputs from the same reference bindings used by generation.

    Browser prose is useful for older clients, but it must not override the
    selected media's identity, scene, composition or voice associations.
    """
    from models.minimax_h3.ref2va import align_ref2va_voice_reference_order
    from models.minimax_h3.reference_manifest import validate_reference_manifest
    from services.h3_reference_audio import measure_video_audio_metadata
    from services.h3_sequence_planner import _reference_context

    validated = validate_reference_manifest(
        references, require_files=False, require_visual=False, allow_empty=True,
    )
    measured = measure_video_audio_metadata(validated)
    aligned_prompt, ordered, _remap = align_ref2va_voice_reference_order(prompt, measured)
    relationships, retention, _task_types = _reference_context(ordered)
    return {
        "prompt": aligned_prompt,
        "minimax_h3_references": ordered,
        "image_paths": [item["path"] for item in ordered if item.get("type") == "image" and item.get("path")],
        "reference_context": "\n".join(part for part in (relationships, retention) if part),
    }


def enhancement_request(params: dict, model: dict) -> tuple[dict, bool]:
    """Construct the same native writer inputs used by interactive Enhance."""
    mode = params.get("generation_mode") or ("image" if model.get("image_outputs") else "video")
    h3 = str(model.get("architecture") or "").startswith("minimax_h3")
    omni = bool(model.get("omni_reference"))
    fps = float(model.get("fps") or (24 if h3 else 16))
    total = int(params.get("video_length") or model.get("frames_minimum") or 124)
    window = int((params.get("minimax_h3_sequence_clip_frames") if omni else 0) or 0)
    window = window or int(params.get("sliding_window_size") or model.get("frames_maximum") or total)
    sequence = h3 and total > window and bool(
        params.get("minimax_h3_reference_sequence") if omni else params.get("minimax_h3_multi_window")
    )
    sequence = sequence or bool(model.get("multi_window_sequence_controls") and
        params.get("ltx_multi_window") and total > window)
    images: list[str] = []
    context: list[str] = []
    native_reference_inputs: dict = {}
    if omni:
        native_reference_inputs = canonical_h3_enhancement_inputs(
            str(params.get("prompt") or ""), params.get("minimax_h3_references") or [],
        )
        context.append(native_reference_inputs["reference_context"])
        images.extend(native_reference_inputs["image_paths"])
    elif mode == "image":
        if params.get("image_guide") and "V" in str(params.get("video_prompt_type") or ""):
            images.append(params["image_guide"])
            context.append("Picture 1 is the source/control image. Preserve the requested structure and change only what the user asks to edit.")
        image_refs = params.get("image_refs") or []
        images.extend(image_refs)
        if model.get("moss_edit") and image_refs:
            context.append(
                "The MOSS Image Edit reference attachments follow image_refs order. "
                "The brief assigns their roles; the order map itself does not assign roles."
            )
        elif model.get("instruction_image_edit") and image_refs:
            context.append(
                "Reference image numbers follow image_refs attachment order, beginning at image 1. "
                "Preserve the roles assigned by the user; do not exchange source identities."
            )
    else:
        for field, time in (("image_start", "0.00"), ("image_end", f"{total / fps:.2f}")):
            if params.get(field):
                images.append(params[field])
                context.append(f"At {time} seconds, <Picture {len(images)}> is an exact target frame.")
        positions = re.split(r"[\s,]+", str(params.get("frames_positions") or "").strip())
        keyframes = params.get("image_refs") or [] if "KFI" in str(params.get("video_prompt_type") or "") else []
        for path, position in zip(keyframes, positions):
            images.append(path)
            context.append(f"<Picture {len(images)}> is an exact injected frame at timeline position {position}.")
    payload = {
        "prompt": str(params.get("prompt") or ""),
        "mode": mode, "model_type": params.get("model_type"),
        "resolution": params.get("resolution") if mode == "image" else None,
        "planning_style": "adaptive" if h3 else "faithful",
        "duration_seconds": total / fps, "window_count": 1, "window_size_seconds": window / fps,
        "image_paths": images, "reference_context": "\n".join(context),
        "activated_loras": deepcopy(params.get("activated_loras") or []),
        "audio_guide": params.get("audio_guide"),
        "audio_prompt_type": params.get("audio_prompt_type"),
        "source_audio_transcript_in_prompt": params.get("source_audio_transcript_in_prompt") is True,
        "source_audio_transcript_for_enhancement": params.get("source_audio_transcript_for_enhancement") is True,
        "window_overlap_seconds": float(params.get("sliding_window_overlap") or 0) / fps,
        "window_discard_seconds": float(params.get("sliding_window_discard_last_frames") or 0) / fps,
    }
    payload.update(native_reference_inputs)
    return payload, sequence


async def prepare_enhanced_job(params: dict, model: dict, enhance, prepare, *, previous_prepared: dict | None = None) -> dict:
    """Prepare on a copy; callers checkpoint the result only after full success."""
    body = deepcopy(params)
    if model.get("omni_reference"):
        from models.minimax_h3.ref2va import canonicalize_ref2va_reference_order
        body["prompt"], body["minimax_h3_references"], _ = canonicalize_ref2va_reference_order(
            str(body.get("prompt") or ""), body.get("minimax_h3_references") or [])
    for key in ("_enhance_on_generation", "_deferred_generation_prepare", "_deferred_prompt_enhance",
                "h3_window_plan", "h3_window_prompts", "h3_window_plan_signature", "_h3_window_plan_reviewed",
                "_h3_original_prompt", "_ltx_original_prompt"):
        body.pop(key, None)
    payload, sequence = enhancement_request(body, model)
    check_cancelled()
    result_warnings = []
    if sequence:
        body["minimax_h3_sequence_prompt_mode"] = "adaptive"
        body["minimax_h3_window_storyboard"] = True
        body["ltx_window_prompt_mode"] = "auto"
        from services.h3_plan_retry import retryable_windows
        previous_plan = (previous_prepared or {}).get("h3_window_plan")
        if retryable_windows(previous_plan):
            body["_h3_retry_plan"] = deepcopy(previous_plan)
    else:
        result = await enhance(payload)
        check_cancelled()
        result_warnings = result.get("warnings") or []
        text = str(result.get("enhanced") or "").strip()
        if not text:
            raise ValueError("The prompt enhancer returned an empty prompt.")
        body["prompt"] = text
        body["multi_prompts_gen_type"] = 2
        body["minimax_h3_window_storyboard"] = False
        body["minimax_h3_sequence_prompt_mode"] = "manual"
    prepared = await prepare(body, prepare_only=True)
    check_cancelled()
    if not isinstance(prepared.get("params"), dict):
        raise ValueError("Enhancement did not produce valid generation settings.")
    plan = prepared.get("h3_window_plan") or {}
    warnings = list(dict.fromkeys([*(plan.get("planning_warnings") or []), *result_warnings, *enhancement_warnings()]))
    # Keep warnings/provenance even when the user elects to generate a usable
    # draft without pausing. Exceptions, empty prompts and invalid settings
    # above still fail normally; this option only changes the review gate.
    if "fallback" in str(plan.get("planned_by") or "") or warnings:
        auto_continue = current_settings({}).get("enhance_fidelity_auto_continue") is True
        prepared["enhancement_review_required"] = not auto_continue
        if auto_continue:
            prepared["enhancement_review_bypassed"] = True
    prepared["enhancement_warnings"] = warnings
    prepared["enhancement_continuity_reviews"] = enhancement_continuity_reviews()
    return prepared


class StudioJobArchive:
    """Enhancement checkpoints and terminal Studio failures, without browser state."""
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def _path(self, job_id: str) -> Path:
        if not job_id or not all(c.isalnum() or c == '-' for c in job_id):
            raise ValueError("Invalid Studio job ID")
        return self.directory / (job_id + ".json")

    def save(self, job: dict, *_args) -> None:
        with _disk_lock:
            if job.get("dismissed"):
                self.remove(job["id"])
                return
            if not self._eligible(job):
                return
            path = self._path(job["id"])
            self.directory.mkdir(parents=True, exist_ok=True)
            if job.get("enhancement"):
                # Enhancement records are resumable and retain their existing
                # execution checkpoint. Ordinary failures are display history,
                # never an executable request after restart.
                data = {key: deepcopy(value) for key, value in job.items() if not key.startswith('_')}
            else:
                details = public_generation_details(job)
                fields = {
                    "id", "kind", "status", "progress", "step", "total_steps", "phase",
                    "message", "error", "output_files", "created_at", "workspace",
                    "client_submission_id", "show_in_gallery", "oom_info",
                }
                data = {key: deepcopy(value) for key, value in job.items() if key in fields}
                data["params"] = details["params"]
                if "performance_plan" in details:
                    data["performance_plan"] = details["performance_plan"]
            temporary = path.with_suffix('.tmp')
            with temporary.open('w', encoding='utf-8') as file:
                json.dump(data, file, ensure_ascii=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)

    @staticmethod
    def _eligible(job: dict) -> bool:
        return bool(job.get("enhancement")) or is_terminal_studio_failure(job)

    def recover(self) -> dict:
        result = {}
        for path in self.directory.glob('*.json'):
            try:
                job = json.loads(path.read_text(encoding='utf-8'))
                if self._path(job['id']) != path or not self._eligible(job) or job.get('dismissed'):
                    continue
                if job['status'] in {'queued', 'running'}:
                    # Never rerun a possibly finished diffusion pass after an
                    # unclean shutdown. Run queue explicitly resumes it once.
                    job.update(status='held', phase='', message='Recovered after restart — ready to resume')
                    if job['enhancement']['state'] == 'enhancing':
                        job['enhancement']['state'] = 'pending'
                result[job['id']] = job
            except (ValueError, KeyError, TypeError, OSError):
                continue
        return result

    def remove(self, job_id: str) -> None:
        with _disk_lock:
            self._path(job_id).unlink(missing_ok=True)
