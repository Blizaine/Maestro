"""Lightweight video codec settings shared by native saves and joins."""

import os
import re
import shutil
import subprocess
from functools import lru_cache


NVIDIA_VIDEO_ENCODERS = {
    "h264_nvenc": ("libx264_8", 19),
    "hevc_nvenc": ("libx265_28", 24),
}


@lru_cache(maxsize=16)
def _legacy_video_sync(executable: str) -> bool:
    """Use -vsync only for older FFmpeg builds which advertise it alone."""
    try:
        probe = subprocess.run(
            [executable, "-hide_banner", "-h", "full"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            timeout=6, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    flags = set(re.findall(r"(?m)^\s*-(vsync|fps_mode)\b", probe.stdout or ""))
    return probe.returncode == 0 and flags == {"vsync"}


def ffmpeg_sync_args(ffmpeg_bin: str, mode: str = "cfr") -> tuple[str, str]:
    """Return an output option pair for the selected FFmpeg executable."""
    if _legacy_video_sync(shutil.which(ffmpeg_bin) or ffmpeg_bin):
        return "-vsync", "0" if mode == "passthrough" else mode
    return "-fps_mode", mode


@lru_cache(maxsize=16)
def ffmpeg_encoder_available(ffmpeg_bin: str, encoder: str) -> bool:
    """Probe actual encoding, since listing an encoder does not test its driver."""
    try:
        result = subprocess.run(
            [
                ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:r=24",
                "-frames:v", "1", "-c:v", encoder, "-f", "null", "-",
            ],
            capture_output=True,
            timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def get_imageio_codec_params(codec_type, container, *, ffmpeg_bin=None):
    """Return the imageio-ffmpeg writer options for one saved-video setting."""
    if codec_type in NVIDIA_VIDEO_ENCODERS:
        fallback, quality = NVIDIA_VIDEO_ENCODERS[codec_type]
        if ffmpeg_bin is None:
            try:
                import imageio_ffmpeg

                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except (ImportError, OSError, RuntimeError):
                ffmpeg_bin = "ffmpeg"
        if ffmpeg_encoder_available(ffmpeg_bin, codec_type):
            return {
                "codec": codec_type,
                "pixelformat": "yuv420p",
                "output_params": [
                    "-preset", "p5", "-rc", "vbr", "-cq", str(quality),
                    "-b:v", "0",
                ],
            }
        codec_type = fallback

    if codec_type == 'libx264_8':
        return {'codec': 'libx264', 'quality': 8, 'pixelformat': 'yuv420p'}
    elif codec_type == 'libx264_10':
        return {'codec': 'libx264', 'quality': 10, 'pixelformat': 'yuv420p'}
    elif codec_type == 'libx265_28':
        return {
            'codec': 'libx265',
            'pixelformat': 'yuv420p',
            'output_params': [
                '-crf', '28', '-x265-params', 'log-level=none',
                '-hide_banner', '-nostats',
            ],
        }
    elif codec_type == 'libx265_8':
        return {
            'codec': 'libx265',
            'pixelformat': 'yuv420p',
            'output_params': [
                '-crf', '8', '-x265-params', 'log-level=none',
                '-hide_banner', '-nostats',
            ],
        }
    elif codec_type == 'libx264_lossless':
        if container == 'mkv':
            return {'codec': 'ffv1', 'pixelformat': 'rgb24'}
        else:  # mp4
            return {
                'codec': 'libx264',
                'output_params': ['-crf', '0'],
                'pixelformat': 'yuv444p',
            }
    else:  # Match save_video's compatibility fallback.
        return {'codec': 'libx264', 'pixelformat': 'yuv420p'}


def get_video_encoding(codec_type='libx264_8', container='mp4', *, ffmpeg_bin=None):
    """Resolve a saved-video setting to its container and ffmpeg arguments.

    imageio-ffmpeg maps H.264 quality to CRF as
    ``int((1 - quality / 10) * 51)``. Keep joined videos on the same path as
    native saves, including the container-specific lossless format.
    """
    codec_type = codec_type or 'libx264_8'
    container = str(container or 'mp4').lower().lstrip('.')
    if container not in ('mp4', 'mkv'):
        raise ValueError(f"Unsupported video container: {container!r}")
    if codec_type not in NVIDIA_VIDEO_ENCODERS and codec_type not in (
        'libx264_8', 'libx264_10', 'libx264_lossless', 'libx265_8', 'libx265_28',
    ):
        raise ValueError(f"Unsupported video codec: {codec_type!r}")

    params = get_imageio_codec_params(
        codec_type, container, ffmpeg_bin=ffmpeg_bin or os.environ.get("FFMPEG_BINARY", "ffmpeg"),
    )
    ffmpeg_args = [
        '-c:v', params['codec'],
        '-pix_fmt', params['pixelformat'],
    ]
    if 'quality' in params:
        # This matches imageio-ffmpeg's H.264 quality-to-CRF conversion.
        crf = int((1 - params['quality'] / 10.0) * 51)
        ffmpeg_args.extend(['-crf', str(crf)])
    ffmpeg_args.extend(params.get('output_params') or [])

    return {
        'codec_type': codec_type,
        'container': container,
        'extension': f'.{container}',
        'ffmpeg_args': ffmpeg_args,
    }
