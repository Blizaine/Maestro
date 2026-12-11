import json
import threading
from types import SimpleNamespace

import pytest

from services.background_video_save import BackgroundVideoSave
from services.job_lifecycle import collect_job_outputs, request_cancel


def frames(placement="cpu", size=64):
    return [SimpleNamespace(
        device=SimpleNamespace(type=placement),
        untyped_storage=lambda: SimpleNamespace(nbytes=lambda: size),
    )]


def sidecar(stage, job_id="first"):
    stage.with_suffix(".meta.json").write_text(
        json.dumps({"job_id": job_id}), encoding="utf-8",
    )


def test_background_write_remains_private_and_allows_an_unrelated_job(tmp_path):
    pending = BackgroundVideoSave("first")
    assert pending.reserve(str(tmp_path / "video.mp4"), frames())
    assert not BackgroundVideoSave("second").reserve(str(tmp_path / "video.mp4"), frames())
    first = {"status": "running"}

    def encode(stage):
        stage.write_bytes(b"encoded")
        assert not (tmp_path / stage.name).exists()
        assert not (tmp_path / stage.with_suffix(".meta.json").name).exists()

    try:
        pending.write_video = encode
        assert pending.finish(first, sidecar)
        assert first["output_files"] == ["video_first.mp4"]
        assert first["status"] == "completed"
        assert (tmp_path / "video_first.mp4").read_bytes() == b"encoded"
        assert (tmp_path / "video_first.meta.json").is_file()
        assert collect_job_outputs({}, str(tmp_path), set(),
                                   allow_legacy_fallback=True, job_id="second") == []
    finally:
        pending.close()
    assert not list(tmp_path.glob(".maestro-saving-*"))


def test_abort_during_background_encode_cleans_stage_without_publishing(tmp_path):
    pending = BackgroundVideoSave("first")
    job = {"status": "running"}
    entered = threading.Event()
    ready = threading.Event()
    result = []

    def encode(stage):
        stage.write_bytes(b"partial")
        entered.set()
        assert ready.wait(5)

    try:
        assert pending.reserve(str(tmp_path / "video.mp4"), frames())
        pending.write_video = encode
        worker = threading.Thread(target=lambda: result.append(pending.finish(job, sidecar)))
        worker.start()
        try:
            assert entered.wait(5)
            assert request_cancel(job).changed
        finally:
            ready.set()
            worker.join(5)
        assert result == [False]
        assert job["status"] == "cancelled"
        assert not list(tmp_path.iterdir())
    finally:
        pending.close()


def test_encoder_failure_cleans_stage_and_does_not_publish(tmp_path):
    pending = BackgroundVideoSave("first")

    def fail(stage):
        stage.write_bytes(b"partial")
        raise OSError("test encoding failure")

    try:
        assert pending.reserve(str(tmp_path / "video.mp4"), frames())
        pending.write_video = fail
        with pytest.raises(OSError, match="test encoding failure"):
            pending.finish({"status": "running"}, sidecar)
        assert not list(tmp_path.iterdir())
    finally:
        pending.close()
    assert not pending.reserve(str(tmp_path / "video.mp4"), frames("cuda"))
    assert not pending.reserve(str(tmp_path / "video.mp4"), frames(size=1024 ** 3))
