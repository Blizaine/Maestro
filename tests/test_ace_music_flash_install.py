"""Private ACE setup and upgrade checks, with no live downloads."""
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from services import ace_music_flash_runtime as ace


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(ace, "_cache_root", lambda: tmp_path)
    return ace._ensure_cache_root()


def test_pinokio_python_overrides_are_removed_only_for_ace(paths, monkeypatch):
    settings = {"UV_PYTHON_PREFERENCE": "only-managed", "UV_MANAGED_PYTHON": "1", "UV_NO_MANAGED_PYTHON": "0"}
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("UV_HTTP_TIMEOUT", "45")
    for port in (None, 12345):
        env = ace._subprocess_environment(paths, port=port)
        assert not settings.keys() & env.keys()
        assert env["UV_CACHE_DIR"] == str(paths["uv_cache"])
        assert env["UV_HTTP_TIMEOUT"] == "45"
    assert all(os.environ[key] == value for key, value in settings.items())


@pytest.mark.parametrize("asset", list(ace._RUNTIME_EXECUTABLES))
def test_installed_archive_requires_its_own_verified_binary(paths, monkeypatch, asset):
    binary = paths["binary"]
    binary.parent.mkdir(exist_ok=True)
    binary.write_bytes(b"approved build")
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    monkeypatch.setitem(ace._RUNTIME_EXECUTABLES, asset, digest)
    ace._write_ready_marker(paths, paths["root"] / "python.exe")
    marker = json.loads(paths["marker"].read_text())
    marker["runtime_asset_sha256"] = asset
    paths["marker"].write_text(json.dumps(marker))
    assert ace._read_ready_marker(paths) == marker
    binary.write_bytes(b"unverified build")
    assert ace._read_ready_marker(paths) is None
    marker["runtime_executable_sha256"] = ace._hash_file(binary, "sha256")
    paths["marker"].write_text(json.dumps(marker))
    assert ace._read_ready_marker(paths) is None


def test_failed_or_cancelled_download_keeps_previous_archive_and_retries(paths, monkeypatch):
    target = paths["runtime_archive"]
    target.write_bytes(b"old")
    data = b"replacement"
    args = dict(name=target.name, target=target, expected_size=len(data), url=ace._RUNTIME_ASSET_URL,
                expected_sha256=hashlib.sha256(data).hexdigest(), progress=None)
    for content, error in [(data + b"x", "exceeded"), (data[:-1], "size mismatch"), (b"x" * len(data), "SHA-256")]:
        monkeypatch.setattr(ace.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(content))
        with pytest.raises(ace.AceMusicFlashIntegrityError, match=error):
            ace._download_asset(**args, cancelled=None)
        assert target.read_bytes() == b"old"
        assert not target.with_suffix(".zip.part").exists()
    monkeypatch.setattr(ace.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(data))
    with pytest.raises(ace.AceMusicFlashCancelled):
        ace._download_asset(**args, cancelled=lambda: True)
    assert target.read_bytes() == b"old"
    assert ace._download_asset(**args, cancelled=None).read_bytes() == data


def test_stage_before_replacing_a_working_runtime(paths, monkeypatch):
    binary = paths["binary"]
    binary.parent.mkdir(exist_ok=True)
    binary.write_bytes(b"installed")
    with zipfile.ZipFile(paths["runtime_archive"], "w") as z:
        z.writestr("acemusic.exe", b"new")
    def install():
        ace._install_archive_executable(paths["runtime_archive"], binary, expected_version="0.1.0",
                                        progress=None, cancelled=None)
    monkeypatch.setattr(ace, "_run_command", lambda *a, **kw: pytest.fail("unverified executable"))
    with pytest.raises(ace.AceMusicFlashIntegrityError, match="SHA-256"):
        install()
    monkeypatch.setitem(ace._RUNTIME_EXECUTABLES, ace._RUNTIME_ASSET_SHA256, hashlib.sha256(b"new").hexdigest())
    monkeypatch.setattr(ace, "_run_command", lambda *a, **kw: "acemusic 0.1.01")
    with pytest.raises(ace.AceMusicFlashIntegrityError, match="version"):
        install()
    assert binary.read_bytes() == b"installed"
    monkeypatch.setattr(ace, "_run_command", lambda *a, **kw: "acemusic 0.1.0 (ACE Music V1 Flash)")
    install()
    assert binary.read_bytes() == b"new"
    assert list(binary.parent.iterdir()) == [binary]
