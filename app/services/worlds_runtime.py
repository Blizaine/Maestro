"""Small runtime boundary for native Worlds jobs and their saved state.

This module imports no model, Torch, or memory backend during UI/API startup.
"""
from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path
import tempfile
from urllib.parse import quote
from zipfile import BadZipFile, ZipFile

MAX_WORLD_BYTES = 3 << 30
IRIS_MODEL_TYPE = "abot_world_iris_5b"


def _requires_pixelumm_ack(model_def) -> bool:
    architecture = model_def.get("architecture", model_def.get("model_type", "hy_nomas"))
    return architecture != IRIS_MODEL_TYPE


def world_runtime_context(model_def, custom_settings):
    """Validate saved request options before any world model asset is loaded."""
    if not model_def.get("world_model"):
        return {}
    settings = custom_settings if isinstance(custom_settings, dict) else {}
    if _requires_pixelumm_ack(model_def) and settings.get("acknowledge_pixelumm_noncommercial") is not True:
        raise ValueError("Worlds requires acknowledgement of PixelUMM's non-commercial research/evaluation terms.")
    if settings.get("world_output") != "world_video":
        raise ValueError("Worlds jobs must save both their video and world state.")
    if _requires_pixelumm_ack(model_def):
        return {"acknowledge_pixelumm_noncommercial": True}
    return {"world_output": "world_video"}


def world_generation_context(model_def, custom_settings):
    if not model_def.get("world_model"):
        return {}
    world_runtime_context(model_def, custom_settings)
    return {"world_output": "world_video"}


def persist_world_sidecar(media_path, side_files, model_def):
    """Atomically save the sole supported companion after primary media exists.

    Names cannot come from a model or client. The destination always shares
    the completed video's basename; storage validates its contents before
    publishing it in the Worlds library.
    """
    if not side_files:
        if model_def.get("world_model"):
            raise ValueError("World generation did not return its saved state.")
        return None
    if not model_def.get("world_model") or set(side_files) != {".wgpworld"}:
        raise ValueError("Unexpected model sidecar files.")
    data = side_files[".wgpworld"]
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_WORLD_BYTES:
        raise ValueError("World sidecar is empty, invalid, or exceeds its size bound.")
    media = Path(media_path)
    if media.suffix.lower() != ".mp4" or not media.is_file():
        raise ValueError("World sidecar requires its completed MP4 video.")
    return _persist_companion(media.with_suffix(".wgpworld"), data)


def persist_reconstruction_sidecar(media_path, side_files):
    if not side_files or set(side_files) != {".lingbot.zip"}:
        raise ValueError("Scene reconstruction did not return its downloadable archive.")
    data = side_files[".lingbot.zip"]
    media = Path(media_path)
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_WORLD_BYTES or not media.is_file():
        raise ValueError("Scene reconstruction archive or preview is missing or exceeds its size bound.")
    required = {"scene.ply", "points.ply", "cameras.json", "manifest.json"}
    try:
        with ZipFile(BytesIO(data)) as archive:
            names = archive.namelist()
            if len(set(names)) != len(names) or not required <= set(names) <= required | {"depth_confidence.npz"}:
                raise ValueError("Scene reconstruction archive contains unexpected files.")
            if any(archive.getinfo(name).file_size <= 0 for name in required):
                raise ValueError("Scene reconstruction is missing geometry or camera data.")
            if archive.getinfo("manifest.json").file_size > 32 * 1024:
                raise ValueError("Scene reconstruction manifest exceeds its size bound.")
            manifest = json.loads(archive.read("manifest.json"))
            if (
                not isinstance(manifest, dict)
                or manifest.get("format") != "lingbot-map2-scene"
                or manifest.get("version") != 1
                or sorted(names) != sorted([*(manifest.get("files") or []), "manifest.json"])
            ):
                raise ValueError("Scene reconstruction manifest does not describe the archive.")
    except BadZipFile as error:
        raise ValueError("Scene reconstruction did not return a valid ZIP archive.") from error
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as error:
        raise ValueError("Scene reconstruction returned an invalid manifest.") from error
    return _persist_companion(media.with_suffix(".lingbot.zip"), data)


def persist_image_review(media_path, side_files):
    """Save the SenseNova text review beside the finished image."""
    data = side_files.get("_critique.txt")
    media = Path(media_path)
    if set(side_files) != {"_critique.txt"} or not isinstance(data, bytes) or not 0 < len(data) <= 256 * 1024:
        raise ValueError("Image review returned an invalid text report.")
    data.decode("utf-8")
    if not media.is_file():
        raise FileNotFoundError("The reviewed image is unavailable.")
    return _persist_companion(media.with_name(media.stem + "_critique.txt"), data)


def reconstruction_report(job):
    output_dir = job.get("out_dir")
    if job.get("status") != "completed" or not output_dir:
        return None
    query = "?workspace=" + quote(str(job.get("workspace") or "default"), safe="")
    for name in job.get("output_files", []):
        if not isinstance(name, str) or not name or Path(name).name != name:
            continue
        preview = Path(output_dir) / name
        archive = preview.with_suffix(".lingbot.zip")
        if preview.is_file() and archive.is_file():
            return {
                "preview_url": "/api/v1/file/" + quote(preview.name, safe="") + query,
                "archive_url": "/api/v1/file/" + quote(archive.name, safe="") + query,
                "archive_filename": archive.name,
            }
    return None


def _persist_companion(destination, data):
    # A reused filename must never silently replace an earlier companion.
    if destination.exists():
        if destination.read_bytes() == data:
            return str(destination)
        raise FileExistsError("A different companion already uses this output name.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".world-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # Generation output names are exclusive to this worker. os.replace
        # keeps an interrupted write from exposing a partial file.
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(destination)
