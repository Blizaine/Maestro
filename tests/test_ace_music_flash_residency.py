"""Exercise the same cross-thread service lifecycle used by Studio and Director."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import Mock
import queue
import subprocess
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from services import ace_music_flash_runtime as runtime


@pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher fallback")
def test_launcher_exit_reaps_only_the_owned_worker():
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        with ExitStack() as resources:
            runtime._guard_process_tree(child, resources)
            assert child.poll() is None
        child.wait(timeout=5)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@pytest.fixture
def workers(monkeypatch, tmp_path):
    """Keep the real resource stack, temp directory and (on Windows) file lock."""
    started = []
    monkeypatch.setattr(runtime, "_cache_root", lambda: tmp_path / "cache" / "ace")
    monkeypatch.setattr(runtime, "_assert_supported_platform", lambda: None)
    if sys.platform != "win32":
        monkeypatch.setattr(runtime, "_exclusive_runtime_lock", lambda _: nullcontext())
    monkeypatch.setattr(runtime, "_prepare_unlocked", lambda **kw: {"installed": True})
    monkeypatch.setattr(runtime, "_subprocess_environment", lambda *a, **kw: {})
    monkeypatch.setattr(runtime, "_guard_process_tree", lambda *a: None)
    monkeypatch.setattr(runtime, "_wait_until_ready", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "_allocate_loopback_port", lambda: 23000 + len(started))
    monkeypatch.setattr(runtime, "_service_identity", lambda url: True)
    monkeypatch.setattr(runtime, "_request_json", lambda *a, **kw: {"readiness": "ready", "busy": False})

    def start(command, **kw):
        proc = Mock(pid=100 + len(started), folder=Path(command[-1]))
        proc.poll.return_value = None
        started.append(proc)
        messages = queue.Queue()
        messages.put(None)
        return proc, messages, [], threading.Lock(), Mock()

    monkeypatch.setattr(runtime, "_start_logged_process", start)
    try:
        yield started
    finally:
        runtime.release_ace_music_flash()


def test_two_queue_threads_reuse_then_manual_release_and_reload(workers):
    def render():
        with runtime.open_ace_music_flash() as url:
            assert runtime.is_ace_music_flash_loaded()
            return url

    first = render()
    assert workers[0].folder.exists()
    with ThreadPoolExecutor(max_workers=1) as other:
        assert other.submit(render).result(timeout=5) == first
        assert len(workers) == 1
        workers[0].wait.assert_not_called()
        other.submit(runtime.release_ace_music_flash).result(timeout=5)
    runtime.release_ace_music_flash()
    workers[0].wait.assert_called_once()
    assert not workers[0].folder.exists()
    assert not runtime.is_ace_music_flash_loaded()
    assert render() != first


def test_concurrent_gpu_request_cannot_interrupt_a_song(workers):
    with ThreadPoolExecutor(max_workers=1) as other:
        with runtime.open_ace_music_flash():
            with pytest.raises(runtime.AceMusicFlashRuntimeError, match="busy"):
                runtime.release_ace_music_flash(wait=False)
            pending = other.submit(runtime.release_ace_music_flash)
            assert not pending.done()
            workers[0].wait.assert_not_called()
        pending.result(timeout=5)
    assert not runtime.is_ace_music_flash_loaded()


def test_completed_take_cleanup_is_scoped_to_its_private_worker(workers):
    with runtime.open_ace_music_flash() as base:
        take = workers[0].folder / "versions" / ("a" * 32)
        take.mkdir(parents=True)
        (take / "audio.f32").write_bytes(b"render")
        other = take.with_name("b" * 32)
        other.mkdir()
        runtime.discard_ace_render_cache("wrong-service", take.name)
        runtime.discard_ace_render_cache(base, "../versions")
        assert take.is_dir()
        runtime.discard_ace_render_cache(base, take.name)
        assert not take.exists()
        assert other.exists()


@pytest.mark.parametrize("failure", ["exited", "failed", "busy", "timeout"])
def test_unhealthy_process_is_replaced_before_next_request(workers, monkeypatch, failure):
    with runtime.open_ace_music_flash() as first:
        pass
    if failure == "exited":
        workers[0].poll.return_value = 1
        assert not runtime.is_ace_music_flash_loaded()
    elif failure == "timeout":
        monkeypatch.setattr(runtime, "_request_json", Mock(side_effect=TimeoutError()))
        monkeypatch.setattr(runtime, "_terminate_process_tree", Mock())
    else:
        info = {"readiness": "failed" if failure == "failed" else "ready", "busy": failure == "busy"}
        monkeypatch.setattr(runtime, "_request_json", lambda *a, **kw: info)
    with runtime.open_ace_music_flash() as second:
        assert second != first and len(workers) == 2
        assert not workers[0].folder.exists()
        if failure == "exited":
            workers[0].wait.assert_not_called()


def test_failed_start_or_render_and_discard_do_not_remain_warm(workers, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(runtime, "_wait_until_ready", Mock(side_effect=RuntimeError("startup")))
        with pytest.raises(RuntimeError, match="startup"), runtime.open_ace_music_flash():
            pytest.fail("startup should have raised")
    with pytest.raises(RuntimeError, match="render"), runtime.open_ace_music_flash():
        raise RuntimeError("render")
    cancelled = threading.Event()
    with runtime.open_ace_music_flash(cancelled=cancelled.is_set):
        cancelled.set()
    assert len(workers) == 3
    assert all(not proc.folder.exists() and proc.wait.call_count == 1 for proc in workers)
    assert not runtime.is_ace_music_flash_loaded()


def test_cancelled_waiter_does_not_evict_healthy_resident(workers):
    with runtime.open_ace_music_flash():
        pass
    with pytest.raises(runtime.AceMusicFlashCancelled), runtime.open_ace_music_flash(cancelled=lambda: True):
        pytest.fail("cancelled request should not run")
    assert runtime.is_ace_music_flash_loaded()
    workers[0].wait.assert_not_called()
