"""Keep one bounded CPU video save independent of the active model."""
from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from services.job_lifecycle import finish_job, is_cancel_requested


_SAVE_SLOT = threading.BoundedSemaphore()
_GIB = 1024 ** 3
_FRAME_LIMIT = 768 * 1024 ** 2


class BackgroundVideoSave:
    def __init__(self, job_id: str):
        self.job_id = job_id
        self.path: Path | None = None
        self.write_video: Callable[[Path], None] | None = None

    def reserve(self, path: str, frames) -> bool:
        """Decline promptly when frames are on-device or headroom is tight."""
        if self.path is not None or not frames:
            return False
        if any(frame.device.type != "cpu" for frame in frames):
            return False
        frame_bytes = sum(frame.untyped_storage().nbytes() for frame in frames)
        if frame_bytes > _FRAME_LIMIT:
            return False
        import psutil

        if psutil.virtual_memory().available < max(2 * _GIB, 3 * frame_bytes):
            print("  [Saving] Waiting for video encoding because system RAM is low.")
            return False
        if not _SAVE_SLOT.acquire(blocking=False):
            return False
        output = Path(path).absolute()
        # The next job may use the same prompt, seed, or output name.
        # Make this job's private reservation independent of that job.
        self.path = output.with_stem(f"{output.stem}_{self.job_id}")
        return True

    def close(self) -> None:
        if self.path is not None:
            self.path = None
            self.write_video = None
            _SAVE_SLOT.release()

    def finish(self, job: dict, write_sidecar: Callable[[Path], None]) -> bool:
        """Write privately, then publish metadata and video in that order."""
        path, write_video = self.path, self.write_video
        if path is None or write_video is None:
            raise RuntimeError("Background video save has no output.")
        if is_cancel_requested(job):
            return False
        with tempfile.TemporaryDirectory(prefix=".maestro-saving-", dir=path.parent) as tmp:
            stage = Path(tmp) / path.name
            write_video(stage)
            if is_cancel_requested(job):
                return False
            if not stage.is_file() or stage.stat().st_size == 0:
                raise RuntimeError("Video encoding produced no output.")
            write_sidecar(stage)
            if not stage.with_suffix(".meta.json").is_file():
                raise RuntimeError("Video metadata could not be saved.")
            companions = [
                item for item in (stage.with_suffix(".json"), stage.with_suffix(".meta.json"))
                if item.is_file()
            ]

            def publish() -> None:
                pending = [(source, path.with_name(source.name)) for source in (*companions, stage)]
                if any(destination.exists() for _, destination in pending):
                    raise FileExistsError(f"Output already exists: {path.name}")
                moved = []
                try:
                    for source, destination in pending:
                        os.replace(source, destination)
                        moved.append(destination)
                except OSError:
                    for destination in moved:
                        destination.unlink(missing_ok=True)
                    raise

            return finish_job(
                job, "completed", publish=publish, output_files=[path.name],
                progress=100, step=0, total_steps=0, phase="", message="Done",
            )


def write_staged_video(
    stage: Path,
    *,
    frames,
    fps,
    audio,
    audio_rate,
    container,
    video_codec,
    audio_codec,
    metadata,
    metadata_type,
    embedded_images,
) -> None:
    """Encode and mux host-owned frames and audio without calling the model."""
    from shared.utils.audio_video import (
        combine_and_concatenate_video_with_audio_tracks,
        save_video,
        write_wav_file,
    )

    silent_path = stage if audio is None else stage.with_stem(f"{stage.stem}_silent")
    save_video(
        tensor=frames, save_file=str(silent_path), fps=fps, nrow=1,
        normalize=True, value_range=(-1, 1), codec_type=video_codec, container=container,
    )
    if audio is not None:
        wav_path = stage.with_suffix(".wav")
        write_wav_file(str(wav_path), audio, audio_rate)
        tracks = [str(wav_path)]
        combine_and_concatenate_video_with_audio_tracks(
            str(stage), str(silent_path), [], tracks, 0,
            int(audio_rate),
            new_audio_from_start=True, source_audio_metadata=[], audio_codec_key=audio_codec,
        )
    if metadata_type == "json":
        import json

        stage.with_suffix(".json").write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    elif metadata_type == "metadata":
        from shared.utils.video_metadata import save_video_metadata

        save_video_metadata(str(stage), metadata, embedded_images)
