"""Ordered-frame decoding for LingBot-Map 2 scene reconstruction."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

from shared.utils.video_decode import (
    _build_corrected_video_filter,
    _resolve_media_binary,
    decode_video_frames_ffmpeg,
    probe_video_stream_metadata,
)


def decode_video_frame_indices_ffmpeg(video_path, frame_indices, bridge="torch"):
    """Decode only selected frames, keeping the input order and supporting repeats."""
    if torch.is_tensor(frame_indices):
        frame_indices = frame_indices.detach().cpu().tolist()
    requested = [int(index) for index in frame_indices]
    metadata = probe_video_stream_metadata(video_path)
    if metadata is None:
        raise RuntimeError(f"Unable to probe scene video {video_path}.")
    height, width = int(metadata["display_height"]), int(metadata["display_width"])
    if not requested:
        empty = np.empty((0, height, width, 3), dtype=np.uint8)
        return torch.from_numpy(empty) if bridge == "torch" else empty
    if min(requested) < 0 or max(requested) >= int(metadata["frame_count"]):
        raise ValueError("A selected scene frame is outside the reference video.")

    unique = sorted(set(requested))
    first, last = unique[0], unique[-1]
    span = last - first + 1
    if span <= len(unique) * 3:
        decoded = decode_video_frames_ffmpeg(video_path, first, span, bridge="numpy")
        result = decoded[[index - first for index in requested]]
        return torch.from_numpy(result) if bridge == "torch" else result

    ffmpeg = _resolve_media_binary("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to decode the selected LingBot reference frames.")
    select = "+".join(f"eq(n\\,{index})" for index in unique)
    filters = [f"select={select}", "setpts=N/FRAME_RATE/TB"]
    corrected = _build_corrected_video_filter(metadata)
    if corrected:
        filters.append(corrected)
    command = [ffmpeg, "-v", "error", "-nostdin", "-threads", "0", "-i", str(video_path),
               "-an", "-sn", "-vf", ",".join(filters), "-fps_mode", "passthrough",
               "-frames:v", str(len(unique)), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = width * height * 3
    frames = np.empty((len(unique), height, width, 3), dtype=np.uint8)
    count = 0
    try:
        assert process.stdout is not None
        while count < len(unique):
            chunk = bytearray()
            while len(chunk) < frame_bytes:
                part = process.stdout.read(frame_bytes - len(chunk))
                if not part:
                    break
                chunk.extend(part)
            if len(chunk) != frame_bytes:
                break
            frames[count] = np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3)
            count += 1
        return_code = process.wait()
    finally:
        if process.stdout is not None:
            process.stdout.close()
    if return_code != 0 or count != len(unique):
        raise RuntimeError(f"FFmpeg could not decode the selected frames from {video_path}.")
    positions = {index: position for position, index in enumerate(unique)}
    result = frames[[positions[index] for index in requested]]
    return torch.from_numpy(result) if bridge == "torch" else result


def tensor_video_to_rgb(video):
    """Convert Maestro's predecoded video tensor to ordered uint8 RGB frames."""
    if isinstance(video, (list, tuple)) and video and not torch.is_tensor(video):
        import PIL.Image

        if all(isinstance(frame, PIL.Image.Image) for frame in video):
            return np.stack([np.asarray(frame.convert("RGB")) for frame in video])
    if torch.is_tensor(video):
        values = video.detach()
        if values.ndim == 5:
            if values.shape[0] != 1:
                raise ValueError("LingBot-Map accepts one reference video at a time.")
            values = values[0]
        if values.ndim != 4:
            raise ValueError("LingBot reference video frames must be a four-dimensional tensor.")
        if values.shape[0] in (1, 3, 4):  # Maestro C,T,H,W
            values = values.permute(1, 2, 3, 0)
        elif values.shape[1] in (1, 3, 4):  # T,C,H,W
            values = values.permute(0, 2, 3, 1)
        elif values.shape[-1] not in (1, 3, 4):
            raise ValueError("LingBot reference video needs grayscale, RGB, or RGBA frames.")
        values = values[..., :3].to(device="cpu")
        if values.shape[-1] == 1:
            values = values.expand(*values.shape[:-1], 3)
        if values.dtype == torch.uint8:
            return values.contiguous().numpy()
        values = values.float()
        low, high = float(values.min()), float(values.max())
        if low < -0.01:
            values = (values + 1) * 127.5
        elif high <= 1.01:
            values = values * 255
        return values.round_().clamp_(0, 255).to(torch.uint8).contiguous().numpy()
    if isinstance(video, np.ndarray) and video.ndim == 4:
        values = video
        if values.shape[0] in (1, 3, 4):
            values = values.transpose(1, 2, 3, 0)
        elif values.shape[-1] not in (1, 3, 4):
            raise ValueError("LingBot reference video needs grayscale, RGB, or RGBA frames.")
        values = values[..., :3]
        if values.shape[-1] == 1:
            values = np.repeat(values, 3, axis=-1)
        if values.dtype != np.uint8:
            values = values.astype(np.float32, copy=False)
            low, high = float(values.min()), float(values.max())
            values = (values + 1) * 127.5 if low < -0.01 else values * 255 if high <= 1.01 else values
            values = np.clip(np.rint(values), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(values)
    raise ValueError("LingBot needs a video path or Maestro's decoded video tensor.")
