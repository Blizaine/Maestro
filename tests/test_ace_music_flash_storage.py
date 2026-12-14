"""ACE Music storage deletion uses only temporary test files."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from services import ace_music_flash_runtime as runtime


@pytest.fixture
def ace_paths(monkeypatch, tmp_path):
    root = tmp_path / "app" / "cache" / "ace_music_flash"
    monkeypatch.setattr(runtime, "_cache_root", lambda: root)
    monkeypatch.setattr(runtime, "_exclusive_runtime_lock", lambda *args, **kwargs: nullcontext())
    paths = runtime._paths()
    paths["models"].mkdir(parents=True)
    paths["songs"].mkdir(parents=True)
    paths["runtime"].mkdir(parents=True)
    (paths["runtime"] / "keep.txt").write_bytes(b"private runtime")
    (paths["songs"] / "my-song.wav").write_bytes(b"user song")
    return paths


def _write(paths, name, data):
    file = paths["models"].joinpath(*Path(name).parts)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return file


def test_storage_counts_actual_snapshot_bytes_and_deletes_weights_only(ace_paths):
    metadata = _write(ace_paths, "dit/config.json", b"configuration")
    dit_weights = _write(ace_paths, "dit/weights.safetensors", b"weight-data")
    decoder_weights = _write(ace_paths, "decoder/weights.safetensors", b"decoder")
    user_extra = _write(ace_paths, "user-notes.txt", b"retain unmanifested content")

    before = runtime.get_ace_music_flash_storage()
    assert before["model_bytes"] == len(b"configuration") + len(b"weight-data") + len(b"decoder")
    assert before["weight_bytes"] == len(b"weight-datadecoder")
    assert len(before["files"]) == 3

    result = runtime.delete_ace_music_flash_weights(expected_preview_token=before["preview_token"])

    assert set(result["deleted"]) == {"dit/weights.safetensors", "decoder/weights.safetensors"}
    assert result["freed_bytes"] == len(b"weight-datadecoder")
    assert not dit_weights.exists()
    assert not decoder_weights.exists()
    assert metadata.read_bytes() == b"configuration"
    assert user_extra.read_bytes() == b"retain unmanifested content"
    assert (ace_paths["songs"] / "my-song.wav").read_bytes() == b"user song"
    assert (ace_paths["runtime"] / "keep.txt").read_bytes() == b"private runtime"


def test_ace_weight_deletion_rejects_resident_worker_and_busy_lock(ace_paths, monkeypatch):
    target = _write(ace_paths, "dit/weights.safetensors", b"weight")
    preview = runtime.get_ace_music_flash_storage()
    monkeypatch.setattr(runtime, "_resident", SimpleNamespace(process=SimpleNamespace(poll=lambda: None)))
    with pytest.raises(runtime.AceMusicFlashRuntimeError, match="resident"):
        runtime.delete_ace_music_flash_weights(expected_preview_token=preview["preview_token"])
    assert target.exists()

    monkeypatch.setattr(runtime, "_resident", None)
    assert runtime._THREAD_LOCK.acquire(blocking=False)
    try:
        with pytest.raises(runtime.AceMusicFlashRuntimeError, match="busy"):
            runtime.delete_ace_music_flash_weights(expected_preview_token=preview["preview_token"])
    finally:
        runtime._THREAD_LOCK.release()
    assert target.exists()


def test_ace_weight_deletion_rejects_changed_snapshot_and_unsafe_paths(ace_paths, monkeypatch):
    target = _write(ace_paths, "dit/weights.safetensors", b"weight")
    preview = runtime.get_ace_music_flash_storage()
    target.write_bytes(b"changed bytes")
    with pytest.raises(runtime.AceMusicFlashRuntimeError, match="changed after review"):
        runtime.delete_ace_music_flash_weights(expected_preview_token=preview["preview_token"])
    assert target.exists()

    monkeypatch.setattr(runtime, "_is_link_or_reparse", lambda path: Path(path) == target)
    unsafe = runtime.get_ace_music_flash_storage()
    assert unsafe["can_delete"] is False
    assert unsafe["weight_bytes"] == 0
    with pytest.raises(runtime.AceMusicFlashRuntimeError, match="unsafe"):
        runtime.delete_ace_music_flash_weights(expected_preview_token=unsafe["preview_token"])
    assert target.exists()


def test_ace_weight_deletion_rejects_out_of_scope_model_root(ace_paths, monkeypatch, tmp_path):
    outside = tmp_path / "outside-models"
    outside.mkdir()
    protected = outside / "dit" / "weights.safetensors"
    protected.parent.mkdir()
    protected.write_bytes(b"do not touch")
    paths = dict(ace_paths)
    paths["models"] = outside
    monkeypatch.setattr(runtime, "_paths", lambda: paths)

    storage = runtime.get_ace_music_flash_storage()
    assert storage["can_delete"] is False
    with pytest.raises(runtime.AceMusicFlashRuntimeError, match="unsafe"):
        runtime.delete_ace_music_flash_weights(expected_preview_token=storage["preview_token"])
    assert protected.read_bytes() == b"do not touch"


def test_ace_weight_deletion_reports_partial_filesystem_failure(ace_paths, monkeypatch):
    removable = _write(ace_paths, "decoder/weights.safetensors", b"first weight")
    locked = _write(ace_paths, "dit/weights.safetensors", b"locked weight")
    preview = runtime.get_ace_music_flash_storage()
    original_unlink = Path.unlink

    def unlink(path, *args, **kwargs):
        if path == locked:
            raise PermissionError("file is in use")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    result = runtime.delete_ace_music_flash_weights(expected_preview_token=preview["preview_token"])
    assert result["deleted"] == ["decoder/weights.safetensors"]
    assert result["freed_bytes"] == len(b"first weight")
    assert result["errors"] == ["dit/weights.safetensors: file is in use"]
    assert not removable.exists()
    assert locked.read_bytes() == b"locked weight"
