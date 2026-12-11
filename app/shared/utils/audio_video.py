import subprocess
import tempfile, os
import math
import ffmpeg
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import cv2
import tempfile
import imageio
import binascii
import torchvision
import torch
from PIL import Image
import os.path as osp
import json
import numpy as np
import soundfile as sf
from services.video_encoding import NVIDIA_VIDEO_ENCODERS, get_imageio_codec_params

def rand_name(length=8, suffix=''):
    name = binascii.b2a_hex(os.urandom(length)).decode('utf-8')
    if suffix:
        if not suffix.startswith('.'):
            suffix = '.' + suffix
        name += suffix
    return name


def _prepare_audio_array(audio_data):
    if torch.is_tensor(audio_data):
        audio_data = audio_data.detach().cpu().float().numpy()
    else:
        audio_data = np.asarray(audio_data, dtype=np.float32)
    if audio_data.ndim == 2 and audio_data.shape[0] <= 8 and audio_data.shape[1] > audio_data.shape[0]:
        audio_data = audio_data.T
    return audio_data


def write_wav_file(path, audio_data, sample_rate):
    audio_array = _prepare_audio_array(audio_data)
    # Write-then-rename: libsndfile writes the WAV header with a zero
    # frame count and only patches it on close, so a reader that hits
    # the file mid-write (the gallery polls the outputs folder and the
    # browser caches media responses) sees a "complete" file with a
    # fraction of the duration. The final filename must only ever
    # exist fully written. ".tmp" extension keeps the partial out of
    # the outputs listing's media-extension filter.
    tmp_path = str(path) + ".tmp"
    # soundfile infers the container from the extension; the .tmp suffix
    # hides it, so derive the format from the FINAL path instead.
    fmt = (os.path.splitext(str(path))[1][1:] or "wav").upper()
    sf.write(tmp_path, audio_array, int(sample_rate), format=fmt)
    os.replace(tmp_path, path)
    return path


def create_silent_wav_file(output_dir=None, duration_seconds=0.0, sample_rate=16000, prefix="null_audio_"):
    """Write a silent WAV file and return its path.

    Used by Silent Movie Mode: models with `auto_null_audio` set in
    their model_def can be invoked without an explicit audio source.
    `generate_video` synthesizes a zero-amplitude WAV of the requested
    duration so the audio-conditioned pipeline still gets a valid file.
    (Upstream Wan2GP added this in commit d7547d9.)
    """
    sample_rate = int(sample_rate)
    num_samples = max(1, int(np.ceil(float(duration_seconds) * sample_rate)))
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=".wav", dir=output_dir)
    os.close(fd)
    return write_wav_file(path, np.zeros(num_samples, dtype=np.float32), sample_rate)


def resample_audio_array(audio_data, source_sample_rate, target_sample_rate):
    audio_array = np.asarray(audio_data, dtype=np.float32)
    source_sample_rate = int(source_sample_rate or 0)
    target_sample_rate = int(target_sample_rate or 0)
    if audio_array.size == 0 or source_sample_rate <= 0 or target_sample_rate <= 0 or source_sample_rate == target_sample_rate:
        return audio_array.astype(np.float32, copy=False)
    import torchaudio.functional as taF
    wave = torch.from_numpy(audio_array.T.copy() if audio_array.ndim == 2 else audio_array[None].copy()).to(dtype=torch.float32)
    # Torchaudio's scalar helpers otherwise inherit MMGP's CUDA default even
    # though this waveform and the returned window-join audio live on CPU.
    with torch.device("cpu"):
        resampled = taF.resample(wave, source_sample_rate, target_sample_rate).cpu().numpy()
    return (resampled.T if audio_array.ndim == 2 else resampled[0]).astype(np.float32, copy=False)


def append_sliding_window_audio(existing_audio_data, existing_audio_path, generated_audio, audio_sampling_rate, committed_audio_samples, existing_audio_sample_rate=None):
    """Prepend committed prefix audio (from existing source/data) to a generated
    audio chunk, resampling the prefix to match the generated chunk's rate. Used
    at the first sliding-window join to splice any pre-existing audio source to
    the freshly generated window output."""
    generated_audio = np.asarray(generated_audio, dtype=np.float32)
    if generated_audio.size == 0:
        return generated_audio
    prefix_sample_rate = int(existing_audio_sample_rate or audio_sampling_rate)
    if existing_audio_data is not None:
        prefix_audio = np.asarray(existing_audio_data, dtype=np.float32)
    elif existing_audio_path:
        prefix_audio, prefix_sample_rate = sf.read(os.fspath(existing_audio_path), dtype="float32", always_2d=generated_audio.ndim == 2)
    else:
        return generated_audio
    if prefix_sample_rate != int(audio_sampling_rate):
        prefix_audio = resample_audio_array(prefix_audio, prefix_sample_rate, audio_sampling_rate)
    prefix_audio = prefix_audio[:max(0, int(committed_audio_samples))]
    if prefix_audio.size == 0:
        return generated_audio
    if prefix_audio.ndim != generated_audio.ndim:
        prefix_audio = prefix_audio[:, None] if prefix_audio.ndim == 1 else prefix_audio
        generated_audio = generated_audio[:, None] if generated_audio.ndim == 1 else generated_audio
    if prefix_audio.ndim == 2 and prefix_audio.shape[1] != generated_audio.shape[1]:
        prefix_audio = np.repeat(prefix_audio[:, :1], generated_audio.shape[1], axis=1) if prefix_audio.shape[1] == 1 else prefix_audio[:, :generated_audio.shape[1]]
    return np.concatenate([prefix_audio, generated_audio], axis=0)


def _compute_active_abs_amplitude(audio_data):
    abs_audio = np.abs(np.asarray(audio_data, dtype=np.float32)).reshape(-1)
    if abs_audio.size == 0:
        return 0.0, 0.0
    avg_abs = float(abs_audio.mean())
    if avg_abs <= 0.0:
        return 0.0, 0.0
    threshold = 0.1 * avg_abs
    active_mask = abs_audio > threshold
    active_avg_abs = float(abs_audio[active_mask].mean()) if np.any(active_mask) else avg_abs
    return avg_abs, active_avg_abs


def normalize_audio_pair_volumes_to_temp_files(audio_path1, audio_path2, output_dir=None, prefix="audio_norm_"):
    audio1, sr1 = sf.read(os.fspath(audio_path1), dtype="float32", always_2d=False)
    audio2, sr2 = sf.read(os.fspath(audio_path2), dtype="float32", always_2d=False)

    avg1, active1 = _compute_active_abs_amplitude(audio1)
    avg2, active2 = _compute_active_abs_amplitude(audio2)
    midpoint = 0.5 * (active1 + active2)
    eps = 1e-8
    gain1 = midpoint / active1 if active1 > eps else 1.0
    gain2 = midpoint / active2 if active2 > eps else 1.0

    norm1 = np.clip(np.asarray(audio1, dtype=np.float32) * float(gain1), -1.0, 1.0)
    norm2 = np.clip(np.asarray(audio2, dtype=np.float32) * float(gain2), -1.0, 1.0)

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    fd1, out1 = tempfile.mkstemp(prefix=prefix + "1_", suffix=".wav", dir=output_dir)
    os.close(fd1)
    fd2, out2 = tempfile.mkstemp(prefix=prefix + "2_", suffix=".wav", dir=output_dir)
    os.close(fd2)
    sf.write(out1, norm1, int(sr1))
    sf.write(out2, norm2, int(sr2))

    stats = {
        "audio1_avg_abs": float(avg1),
        "audio2_avg_abs": float(avg2),
        "audio1_active_avg_abs": float(active1),
        "audio2_active_avg_abs": float(active2),
        "target_active_avg_abs": float(midpoint),
        "audio1_gain": float(gain1),
        "audio2_gain": float(gain2),
    }
    return out1, out2, stats


def _get_audio_codec_settings(codec_key):
    if not codec_key:
        codec_key = "wav"
    codec_key = str(codec_key).lower()
    if codec_key == "mp3":
        codec_key = "mp3_192"
    settings = {
        "wav": {"ext": "wav", "format": "wav"},
        "mp3_128": {"ext": "mp3", "format": "mp3", "bitrate": "128k"},
        "mp3_192": {"ext": "mp3", "format": "mp3", "bitrate": "192k"},
        "mp3_320": {"ext": "mp3", "format": "mp3", "bitrate": "320k"},
    }
    return settings.get(codec_key, settings["wav"])


def get_mp4_audio_codec_settings(codec_key):
    codec_key = "aac_128" if not codec_key else str(codec_key).lower()
    settings = {
        "aac_128": {"codec": "aac", "bitrate": "128k", "ext": ".aac"},
        "aac_192": {"codec": "aac", "bitrate": "192k", "ext": ".aac"},
        "aac_256": {"codec": "aac", "bitrate": "256k", "ext": ".aac"},
        "aac_320": {"codec": "aac", "bitrate": "320k", "ext": ".aac"},
        "alac": {"codec": "alac", "bitrate": None, "ext": ".m4a"},
    }
    return settings.get(codec_key, settings["aac_128"])


def get_audio_codec_extension(codec_key):
    return _get_audio_codec_settings(codec_key)["ext"]


def _run_ffmpeg_encode(input_path, output_path, codec, bitrate=None, sample_rate=None, drop_video=False):
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", input_path]
    if drop_video:
        cmd.append("-vn")
    cmd += ["-c:a", codec]
    if bitrate:
        cmd += ["-b:a", bitrate]
    if sample_rate:
        cmd += ["-ar", str(int(sample_rate))]
    cmd.append(output_path)
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def save_audio_file(path, audio_data, sample_rate, codec_key="wav"):
    settings = _get_audio_codec_settings(codec_key)
    ext = settings["ext"]
    if not path.lower().endswith(f".{ext}"):
        path = osp.splitext(path)[0] + f".{ext}"
    if settings["format"] == "wav":
        return write_wav_file(path, audio_data, sample_rate)
    fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="audio_")
    os.close(fd)
    try:
        write_wav_file(tmp_path, audio_data, sample_rate)
        _run_ffmpeg_encode(tmp_path, path, "libmp3lame", bitrate=settings.get("bitrate"), sample_rate=sample_rate)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return path


def extract_audio_track_to_wav(video_path, output_path):
    if not video_path:
        return None
    video_path = os.fspath(video_path)
    import ffmpeg
    try:
        ffmpeg.input(video_path).output(output_path, **{"map": "0:a:0", "acodec": "pcm_s16le"}).overwrite_output().run(quiet=True)
    except ffmpeg.Error as err:
        stderr = getattr(err, "stderr", b"")
        if isinstance(stderr, (bytes, bytearray)):
            stderr = stderr.decode("utf-8", errors="ignore")
        stderr = (stderr or str(err)).strip()
        raise RuntimeError(f"ffmpeg audio extract failed for {video_path} -> {output_path}: {stderr}") from err
    return output_path



def extract_audio_tracks(source_video, verbose=False, query_only=False, codec_key="aac_128", temp_format=None):
    """
    Extract all audio tracks from a source video into temporary audio files.

    Returns:
        Tuple:
          - List of temp file paths for extracted audio tracks
          - List of corresponding metadata dicts:
              {'codec', 'sample_rate', 'channels', 'duration', 'language'}
              where 'duration' is set to container duration (for consistency).
    """
    if not os.path.exists(source_video):
        msg = f"ffprobe skipped; file not found: {source_video}"
        if verbose:
            print(msg)
        raise FileNotFoundError(msg)

    try:
        probe = ffmpeg.probe(source_video)
    except ffmpeg.Error as err:
        stderr = getattr(err, 'stderr', b'')
        if isinstance(stderr, (bytes, bytearray)):
            stderr = stderr.decode('utf-8', errors='ignore')
        stderr = (stderr or str(err)).strip()
        message = f"ffprobe failed for {source_video}: {stderr}"
        if verbose:
            print(message)
        raise RuntimeError(message) from err
    audio_streams = [s for s in probe['streams'] if s['codec_type'] == 'audio']
    container_duration = float(probe['format'].get('duration', 0.0))

    if not audio_streams:
        if query_only: return 0
        if verbose: print(f"No audio track found in {source_video}")
        return [], []

    if query_only:
        return len(audio_streams)

    if verbose:
        print(f"Found {len(audio_streams)} audio track(s), container duration = {container_duration:.3f}s")

    file_paths = []
    metadata = []
    if temp_format == "wav":
        audio_settings = {"codec": "pcm_s16le", "bitrate": None, "ext": ".wav"}
    else:
        audio_settings = get_mp4_audio_codec_settings(codec_key)

    for i, stream in enumerate(audio_streams):
        fd, temp_path = tempfile.mkstemp(suffix=f'_track{i}{audio_settings["ext"]}', prefix='audio_')
        os.close(fd)

        output_kwargs = {f'map': f'0:a:{i}', 'acodec': audio_settings["codec"]}
        if audio_settings["bitrate"]:
            output_kwargs['b:a'] = audio_settings["bitrate"]

        # Try to extract this track. If ffmpeg fails (proprietary codec
        # ffmpeg can't decode in the .mov, corrupt stream, container/
        # bitstream mismatch, etc.), capture stderr for the log and
        # SKIP this track rather than aborting the whole job. The caller
        # (e.g. video extend) can proceed without source audio — better
        # to lose audio than to lose the whole generation.
        try:
            ffmpeg.input(source_video).output(temp_path, **output_kwargs).overwrite_output().run(
                capture_stderr=True, quiet=not verbose
            )
        except ffmpeg.Error as err:
            stderr_bytes = getattr(err, "stderr", b"") or b""
            if isinstance(stderr_bytes, (bytes, bytearray)):
                stderr_msg = stderr_bytes.decode("utf-8", errors="ignore")
            else:
                stderr_msg = str(stderr_bytes)
            print(
                f"[extract_audio_tracks] WARNING: failed to extract audio "
                f"track {i} (codec={stream.get('codec_name')}) from "
                f"{source_video}: {stderr_msg.strip()[:300]}. Skipping "
                f"this track; downstream operations will proceed without it."
            )
            try:
                os.remove(temp_path)
            except OSError:
                pass
            continue

        # Only record the path + metadata after a successful extract.
        # Previously these were appended BEFORE the run() call, which
        # left dangling entries pointing at empty / partial temp files
        # when extraction failed.
        file_paths.append(temp_path)
        metadata.append({
            'codec': stream.get('codec_name'),
            'sample_rate': int(stream.get('sample_rate', 0)),
            'channels': int(stream.get('channels', 0)),
            'duration': container_duration,
            'language': stream.get('tags', {}).get('language', None)
        })

    return file_paths, metadata



def get_audio_file_channels(audio_path):
    probe = ffmpeg.probe(os.fspath(audio_path))
    audio_stream = next((stream for stream in probe["streams"] if stream.get("codec_type") == "audio"), None)
    if audio_stream is None or not audio_stream.get("channels"):
        raise ValueError(f"Unable to read audio channel count from {audio_path}")
    return int(audio_stream["channels"])


def slice_audio_file_from_frame(audio_path, start_frame, fps, output_path):
    """Write the source audio tail beginning at one exact video frame.

    H3 output-only reference audio uses this after request preflight has
    decoded its source to WAV. Reading and writing at the source sample rate
    keeps the audio clock aligned without resampling the reference.
    """
    import soundfile as sf

    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Audio timeline frame rate must be positive.")
    start_frame = max(0, int(start_frame or 0))
    with sf.SoundFile(audio_path) as audio_file:
        sample_rate = audio_file.samplerate
        start_sample = int(round(start_frame * sample_rate / fps))
        audio_file.seek(min(start_sample, len(audio_file)))
        data = audio_file.read(dtype="float32")
    sf.write(output_path, data, sample_rate)
    return output_path


def combine_and_concatenate_video_with_audio_tracks(
    save_path_tmp, video_path,
    source_audio_tracks, new_audio_tracks,
    source_audio_duration, audio_sampling_rate,
    new_audio_from_start=False,
    source_audio_metadata=None,
    audio_codec_key="aac_128",
    verbose = False
):
    audio_settings = get_mp4_audio_codec_settings(audio_codec_key)
    audio_codec = audio_settings["codec"]
    audio_bitrate = audio_settings["bitrate"]
    inputs, filters, maps, idx = ['-i', video_path], [], ['-map', '0:v'], 1
    metadata_args = []
    sources = source_audio_tracks or []
    news = new_audio_tracks or []

    duplicate_source = len(sources) == 1 and len(news) > 1
    N = len(news) if source_audio_duration == 0 else max(len(sources), len(news)) or 1

    for i in range(N):
        s = (sources[i] if i < len(sources)
             else sources[0] if duplicate_source else None)
        n = news[i] if len(news) == N else (news[0] if news else None)
        source_index = i if i < len(sources) else 0
        meta = source_audio_metadata[source_index] if s and source_audio_metadata and source_index < len(source_audio_metadata) else {}
        source_channels = int(meta.get('channels', 0) or 0) if s else 0
        if s and source_channels == 0:
            source_channels = get_audio_file_channels(s)
        new_channels = get_audio_file_channels(n) if n else 0
        # Match Wan2GP's per-track mono/stereo layout so a stereo H3 result
        # survives muxing, including joins to mono prefixes or silent gaps.
        channel_layout = 'stereo' if max(source_channels, new_channels) >= 2 else 'mono'

        if source_audio_duration == 0:
            if n:
                inputs += ['-i', n]
                filters.append(f'[{idx}:a]aformat=channel_layouts={channel_layout},apad=pad_dur=100[aout{i}]')
                idx += 1
            else:
                filters.append(f'anullsrc=r={audio_sampling_rate}:cl={channel_layout},apad=pad_dur=100[aout{i}]')
        else:
            if s:
                inputs += ['-i', s]
                needs_filter = (
                    meta.get('codec') != audio_codec or
                    meta.get('sample_rate') != audio_sampling_rate or
                    source_channels != (2 if channel_layout == 'stereo' else 1) or
                    meta.get('duration', 0) < source_audio_duration
                )
                if needs_filter:
                    filters.append(
                        f'[{idx}:a]aresample={audio_sampling_rate},aformat=channel_layouts={channel_layout},'
                        f'apad=pad_dur={source_audio_duration},atrim=0:{source_audio_duration},asetpts=PTS-STARTPTS[s{i}]')
                else:
                    filters.append(
                        f'[{idx}:a]apad=pad_dur={source_audio_duration},atrim=0:{source_audio_duration},asetpts=PTS-STARTPTS[s{i}]')
                if lang := meta.get('language'):
                    metadata_args += ['-metadata:s:a:' + str(i), f'language={lang}']
                idx += 1
            else:
                filters.append(
                    f'anullsrc=r={audio_sampling_rate}:cl={channel_layout},atrim=0:{source_audio_duration},asetpts=PTS-STARTPTS[s{i}]')

            if n:
                inputs += ['-i', n]
                start = '0' if new_audio_from_start else source_audio_duration
                filters.append(
                    f'[{idx}:a]aresample={audio_sampling_rate},aformat=channel_layouts={channel_layout},'
                    f'atrim=start={start},asetpts=PTS-STARTPTS[n{i}]')
                filters.append(f'[s{i}][n{i}]concat=n=2:v=0:a=1[aout{i}]')
                idx += 1
            else:
                filters.append(f'[s{i}]apad=pad_dur=100[aout{i}]')

        maps += ['-map', f'[aout{i}]']

    cmd = ['ffmpeg', '-y', *inputs,
           '-filter_complex', ';'.join(filters),
           *maps, *metadata_args,
           '-c:v', 'copy',
           '-c:a', audio_codec,
           '-ar', str(audio_sampling_rate),
           '-shortest', save_path_tmp]
    if audio_bitrate:
        cmd[-4:-4] = ['-b:a', audio_bitrate]

    if verbose:
        print(f"ffmpeg command: {cmd}")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        try:
            if os.path.isfile(save_path_tmp):
                os.remove(save_path_tmp)
        except OSError:
            pass
        raise Exception(f"FFmpeg error: {e.stderr}") from e
    except Exception:
        try:
            if os.path.isfile(save_path_tmp):
                os.remove(save_path_tmp)
        except OSError:
            pass
        raise


def combine_video_with_audio_tracks(target_video, audio_tracks, output_video,
                                     audio_metadata=None, verbose=False):
    if not audio_tracks:
        if verbose: print("No audio tracks to combine."); return False

    dur = float(next(s for s in ffmpeg.probe(target_video)['streams']
                     if s['codec_type'] == 'video')['duration'])
    if verbose: print(f"Video duration: {dur:.3f}s")

    cmd = ['ffmpeg', '-y', '-i', target_video]
    for path in audio_tracks:
        cmd += ['-i', path]

    cmd += ['-map', '0:v']
    for i in range(len(audio_tracks)):
        cmd += ['-map', f'{i+1}:a']

    for i, meta in enumerate(audio_metadata or []):
        if (lang := meta.get('language')):
            cmd += ['-metadata:s:a:' + str(i), f'language={lang}']

    cmd += ['-c:v', 'copy', '-c:a', 'copy', '-t', str(dur), output_video]

    result = subprocess.run(cmd, capture_output=not verbose, text=True)
    if result.returncode != 0:
        raise Exception(f"FFmpeg error:\n{result.stderr}")
    if verbose:
        print(f"Created {output_video} with {len(audio_tracks)} audio track(s)")
    return True


def cleanup_temp_audio_files(audio_tracks, verbose=False):
    """
    Clean up temporary audio files.
    
    Args:
        audio_tracks: List of audio file paths to delete
        verbose: Enable verbose output (default: False)
        
    Returns:
        Number of files successfully deleted
    """
    deleted_count = 0
    
    for audio_path in audio_tracks:
        try:
            if os.path.exists(audio_path):
                os.unlink(audio_path)
                deleted_count += 1
                if verbose:
                    print(f"Cleaned up {audio_path}")
        except PermissionError:
            print(f"Warning: Could not delete {audio_path} (file may be in use)")
        except Exception as e:
            print(f"Warning: Error deleting {audio_path}: {e}")
    
    if verbose and deleted_count > 0:
        print(f"Successfully deleted {deleted_count} temporary audio file(s)")
    
    return deleted_count


def save_video(tensor,
                save_file=None,
                fps=30,
                codec_type='libx264_8',
                container='mp4',
                nrow=8,
                normalize=True,
                value_range=(-1, 1),
                retry=5):
    """Save tensor as video with configurable codec and container options."""
        
    if torch.is_tensor(tensor) and len(tensor.shape) == 4:
        tensor = tensor.unsqueeze(0)
        
    suffix = f'.{container}'
    cache_file = osp.join('/tmp', rand_name(suffix=suffix)) if save_file is None else save_file
    if not cache_file.endswith(suffix):
        cache_file = osp.splitext(cache_file)[0] + suffix
    
    # Configure codec parameters
    codec_params = _get_codec_params(codec_type, container)
    
    # Process and save
    error = None
    for _ in range(retry):
        using_nvenc = codec_params.get("codec") in NVIDIA_VIDEO_ENCODERS
        staging = tempfile.TemporaryDirectory(
            prefix=".maestro-encoding-", dir=osp.dirname(cache_file) or ".",
            ignore_cleanup_errors=True,
        )
        staged_file = osp.join(staging.name, "video" + suffix)
        try:
            # Write video (silence ffmpeg logs)
            writer = imageio.get_writer(staged_file, fps=fps, ffmpeg_log_level='error', **codec_params)
            try:
                if torch.is_tensor(tensor):
                    # Stream frames to avoid materializing the full video on CPU.
                    if tensor.dtype == torch.uint8 and tensor.ndim == 5 and tensor.shape[0] == 1 and nrow == 1:
                        frames = tensor[0].permute(1, 2, 3, 0)
                        for frame in frames:
                            writer.append_data(frame.cpu().numpy())
                    else:
                        if tensor.dtype == torch.uint8:
                            tensor = tensor.float().div_(127.5).sub_(1.0)
                        for u in tensor.unbind(2):
                            u = u.clamp(min(value_range), max(value_range))
                            grid = torchvision.utils.make_grid(
                                u, nrow=nrow, normalize=normalize, value_range=value_range
                            )
                            frame = grid.mul(255).type(torch.uint8).permute(1, 2, 0).cpu().numpy()
                            writer.append_data(frame)
                elif isinstance(tensor, (list, tuple)) and tensor and torch.is_tensor(tensor[0]):
                    # Frames are streamed one-by-one to imageio here. Unlike the
                    # make_grid tensor path above, FLOAT frames were handed to
                    # imageio un-normalized, so it auto-scaled each frame from its
                    # own min/max (per-frame, lossy, and one log warning per frame:
                    # "Lossy conversion from float32 to uint8. Range [-1.0, 1.0]").
                    # Convert floats to uint8 ourselves with a FIXED value_range
                    # affine so the result matches the make_grid path, stays
                    # flicker-free, and silences the warning. uint8 frames are
                    # passed through unchanged.
                    lo, hi = float(min(value_range)), float(max(value_range))
                    for chunk in tensor:
                        if chunk is None:
                            continue
                        if chunk.ndim == 4:
                            if chunk.shape[-1] in (1, 3, 4):
                                frames = chunk
                            else:
                                frames = chunk.permute(1, 2, 3, 0)
                            for frame in frames:
                                frame = frame.cpu()
                                if frame.dtype != torch.uint8:
                                    # OUT-OF-PLACE ops only. FlashVSR frames are
                                    # inference tensors (created under
                                    # torch.inference_mode), and for an already-
                                    # float frame .float() is a no-op that returns
                                    # the SAME tensor — so in-place ops (clamp_/
                                    # sub_/...) raise "Inplace update to inference
                                    # tensor outside InferenceMode is not allowed".
                                    # Out-of-place ops yield a fresh normal tensor.
                                    frame = frame.float().clamp(lo, hi).sub(lo).div(hi - lo).mul(255.0).round().clamp(0.0, 255.0).to(torch.uint8)
                                writer.append_data(frame.numpy())
                        else:
                            writer.append_data(chunk)
                else:
                    for frame in tensor:
                        writer.append_data(frame)
            finally:
                writer.close()

            if not osp.isfile(staged_file) or osp.getsize(staged_file) == 0:
                raise OSError("FFmpeg did not write a video.")
            _atomic_rename_with_retry(staged_file, cache_file)
            return cache_file

        except Exception as e:
            error = e
            print(f"error saving {save_file}: {e}")
            if using_nvenc:
                fallback_codec, _ = NVIDIA_VIDEO_ENCODERS[codec_type]
                codec_params = _get_codec_params(fallback_codec, container)
        finally:
            staging.cleanup()
    raise RuntimeError(f"Could not save video: {error or 'no encoding attempts configured'}") from error


def _get_codec_params(codec_type, container):
    """Get codec parameters based on codec type and container."""
    return get_imageio_codec_params(codec_type, container)




def _atomic_rename_with_retry(src, dst, attempts=8, initial_delay=0.05):
    """os.replace with retry — Windows fails when the destination is open
    by another process (FastAPI's FileResponse holding the file briefly
    while streaming a gallery thumbnail). Retries with exponential backoff
    up to ~6 seconds total. Raises the last error if all attempts fail.
    """
    import time as _time
    delay = initial_delay
    last_exc = None
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            last_exc = e
            if i < attempts - 1:
                _time.sleep(delay)
                delay = min(delay * 2, 1.5)
    if last_exc:
        raise last_exc


def save_image(tensor,
                save_file,
                nrow=8,
                normalize=True,
                value_range=(-1, 1),
                quality='jpeg_95',  # 'jpeg_95', 'jpeg_85', 'jpeg_70', 'jpeg_50', 'webp_95', 'webp_85', 'webp_70', 'webp_50', 'png', 'webp_lossless'
                retry=5):
    """Save tensor as image with configurable format and quality.

    ATOMIC WRITE: writes to a sibling `.tmp_<rand>` file first, then
    `os.replace`s into the final path. This prevents the gallery from
    seeing partial files between the start and end of the encode.
    Without this, FastAPI's FileResponse would happily stream half-
    written bytes (200 OK + matching Content-Length on a truncated
    file), the browser would render a partial image, and `onError`
    on the <img> tag would never fire — the user would have to refresh
    the whole page (losing Studio state) to recover.
    """

    RGBA = tensor.shape[0] == 4
    if RGBA:
        quality = "png"

    # Get format and quality settings
    format_info = _get_format_info(quality)

    # Rename file extension to match requested format
    save_file = osp.splitext(save_file)[0] + format_info['ext']

    # Atomic-write target — same directory as final so os.replace stays
    # on the same filesystem (cross-device os.replace fails on Windows).
    # Insert the random suffix BEFORE the extension so PIL/torchvision
    # still sniff the format correctly from the trailing ".jpg"/".png"/".webp".
    _base, _ext = osp.splitext(save_file)
    tmp_file = _base + ".tmp_" + binascii.b2a_hex(os.urandom(4)).decode('utf-8') + _ext

    # Ensure tensor is float — uint8 causes in-place cast errors in make_grid/save_image
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
        value_range = (0.0, 255.0)

    # Save image
    error = None
    success = False

    for _ in range(retry):
        try:
            tensor = tensor.clamp(min(value_range), max(value_range))

            if format_info['use_pil'] or RGBA:
                # Use PIL for WebP and advanced options
                grid = torchvision.utils.make_grid(tensor, nrow=nrow, normalize=normalize, value_range=value_range)
                # Convert to PIL Image
                grid = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
                mode = 'RGBA' if RGBA else 'RGB'
                img = Image.fromarray(grid, mode=mode)
                img.save(tmp_file, **format_info['params'])
            else:
                # Use torchvision for JPEG and PNG
                torchvision.utils.save_image(
                    tensor, tmp_file, nrow=nrow, normalize=normalize,
                    value_range=value_range, **format_info['params']
                )
            success = True
            break
        except Exception as e:
            error = e
            # Clean up partial temp file from this attempt before retrying.
            try:
                if os.path.exists(tmp_file):
                    os.remove(tmp_file)
            except Exception:
                pass
            continue

    if success:
        try:
            # Atomic rename with Windows file-lock retry. On Windows
            # os.replace fails when the destination is held open by
            # another process — common when FastAPI's FileResponse is
            # streaming the previous version of the file to the gallery.
            _atomic_rename_with_retry(tmp_file, save_file)
        except Exception as e:
            print(f'save_image atomic rename failed after retries, error: {e}', flush=True)
            # Best-effort fallback: leave the .tmp file in place so the
            # caller can recover, but report the rename failure.
            try:
                if os.path.exists(tmp_file) and not os.path.exists(save_file):
                    # Last-ditch non-atomic move so the file at least exists.
                    os.rename(tmp_file, save_file)
            except Exception:
                pass
    else:
        print(f'cache_image failed, error: {error}', flush=True)
        # Clean up any leftover temp file from the final failed attempt.
        try:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
        except Exception:
            pass

    return save_file


def _get_format_info(quality):
    """Get format extension and parameters."""
    formats = {
        # JPEG with PIL (so 'quality' works)
        'jpeg_95': {'ext': '.jpg', 'params': {'quality': 95}, 'use_pil': True},
        'jpeg_85': {'ext': '.jpg', 'params': {'quality': 85}, 'use_pil': True},
        'jpeg_70': {'ext': '.jpg', 'params': {'quality': 70}, 'use_pil': True},
        'jpeg_50': {'ext': '.jpg', 'params': {'quality': 50}, 'use_pil': True},

        # PNG with torchvision
        'png': {'ext': '.png', 'params': {}, 'use_pil': False},

        # WebP with PIL (for quality control)
        'webp_95': {'ext': '.webp', 'params': {'quality': 95}, 'use_pil': True},
        'webp_85': {'ext': '.webp', 'params': {'quality': 85}, 'use_pil': True},
        'webp_70': {'ext': '.webp', 'params': {'quality': 70}, 'use_pil': True},
        'webp_50': {'ext': '.webp', 'params': {'quality': 50}, 'use_pil': True},
        'webp_lossless': {'ext': '.webp', 'params': {'lossless': True}, 'use_pil': True},
    }
    return formats.get(quality, formats['jpeg_95'])


from PIL import Image, PngImagePlugin

def _enc_uc(s):
    try: return b"ASCII\0\0\0" + s.encode("ascii")
    except UnicodeEncodeError: return b"UNICODE\0" + s.encode("utf-16le")

def _dec_uc(b):
    if not isinstance(b, (bytes, bytearray)):
        try: b = bytes(b)
        except Exception: return None
    if b.startswith(b"ASCII\0\0\0"): return b[8:].decode("ascii", "ignore")
    if b.startswith(b"UNICODE\0"):   return b[8:].decode("utf-16le", "ignore")
    return b.decode("utf-8", "ignore")

def save_image_metadata(image_path, metadata_dict, **save_kwargs):
    """Embed metadata in an existing image file.

    ATOMIC WRITE: writes the new (image + embedded metadata) bytes to a
    sibling `.tmp_<rand>` file then `os.replace`s it onto the original.
    Without this, a concurrent gallery HTTP read can land between the
    moment PIL truncates the file for write and the moment it finishes
    streaming the new bytes, returning a torn or zero-byte image.
    """
    tmp_path = None
    try:
        j = json.dumps(metadata_dict, ensure_ascii=False)
        ext = os.path.splitext(image_path)[1].lower()
        # Insert random suffix BEFORE the extension so PIL still sniffs the format.
        _base, _ext = os.path.splitext(image_path)
        tmp_path = _base + ".tmp_" + binascii.b2a_hex(os.urandom(4)).decode('utf-8') + _ext
        # Decode the existing file fully into memory FIRST (with-block
        # closes the source file), then write the new bytes to a sibling
        # temp file. This avoids the prior in-place rewrite race where
        # PIL would open the file, truncate it for write, and stream
        # bytes back to the same path while readers were still mid-fetch.
        with Image.open(image_path) as im:
            im.load()  # force full decode before we close the source
        if ext == ".png":
            pi = PngImagePlugin.PngInfo(); pi.add_text("comment", j)
            im.save(tmp_path, pnginfo=pi, **save_kwargs)
        elif ext in (".jpg", ".jpeg"):
            im.save(tmp_path, comment=j.encode("utf-8"), **save_kwargs)
        elif ext == ".webp":
            import piexif
            exif = {"0th":{}, "Exif":{piexif.ExifIFD.UserComment:_enc_uc(j)}, "GPS":{}, "1st":{}, "thumbnail":None}
            im.save(tmp_path, format="WEBP", exif=piexif.dump(exif), **save_kwargs)
        else:
            raise ValueError("Unsupported format")
        _atomic_rename_with_retry(tmp_path, image_path)
        return True
    except Exception as e:
        print(f"Error saving metadata: {e}")
        # Clean up partial temp file on failure so it doesn't accumulate.
        if tmp_path:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
        return False

def read_image_metadata(image_path):
    try:
        ext = os.path.splitext(image_path)[1].lower()
        with Image.open(image_path) as im:
            if ext == ".png":
                val = (getattr(im, "text", {}) or {}).get("comment") or im.info.get("comment")
                return json.loads(val) if val else None
            if ext in (".jpg", ".jpeg"):
                val = im.info.get("comment")
                if isinstance(val, (bytes, bytearray)): val = val.decode("utf-8", "ignore")
                if val:
                    try: return json.loads(val)
                    except Exception: pass
                exif = getattr(im, "getexif", lambda: None)()
                if exif:
                    uc = exif.get(37510)  # UserComment
                    s = _dec_uc(uc) if uc else None
                    if s:
                        try: return json.loads(s)
                        except Exception: pass
                return None
            if ext == ".webp":
                exif_bytes = Image.open(image_path).info.get("exif")
                if not exif_bytes: return None
                import piexif
                uc = piexif.load(exif_bytes).get("Exif", {}).get(piexif.ExifIFD.UserComment)
                s = _dec_uc(uc) if uc else None
                return json.loads(s) if s else None
            return None
    except Exception as e:
        print(f"Error reading metadata: {e}"); return None

