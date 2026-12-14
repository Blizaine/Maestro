"""Private control-plane identity, backend readiness and bounded audit records."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import platform
import re
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .auth import AuthStore


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0
_WAIT_TIMEOUT = 258


def _windows_pid_presence(
    pid: int,
    enumerate_processes=None,
    *,
    initial_capacity: int = 4096,
    max_capacity: int = 1_048_576,
) -> bool | None:
    """Return membership only from a complete EnumProcesses snapshot.

    ``None`` means the OS call failed, returned malformed counts, or stayed
    truncated at the safety limit. The optional callback keeps the buffer
    growth contract testable without a Windows host.
    """
    if type(pid) is not int or pid <= 0:
        return None
    if initial_capacity < 1 or max_capacity < initial_capacity:
        return None
    if enumerate_processes is None:
        try:
            import ctypes
            from ctypes import wintypes

            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            enum_processes = psapi.EnumProcesses
            enum_processes.argtypes = (
                ctypes.POINTER(wintypes.DWORD), wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
            )
            enum_processes.restype = wintypes.BOOL

            def enumerate_processes(capacity):
                buffer = (wintypes.DWORD * capacity)()
                bytes_needed = wintypes.DWORD()
                ok = enum_processes(buffer, ctypes.sizeof(buffer), ctypes.byref(bytes_needed))
                return bool(ok), buffer, int(bytes_needed.value)
        except Exception:
            return None

    capacity = initial_capacity
    item_size = 4  # DWORD
    while capacity <= max_capacity:
        try:
            ok, values, bytes_needed = enumerate_processes(capacity)
        except Exception:
            return None
        if not ok or isinstance(bytes_needed, bool) or not isinstance(bytes_needed, int):
            return None
        if bytes_needed <= 0 or bytes_needed % item_size:
            return None
        buffer_size = capacity * item_size
        if bytes_needed < buffer_size:
            count = bytes_needed // item_size
            try:
                if len(values) < count:
                    return None
                return pid in values[:count]
            except (TypeError, IndexError):
                return None
        capacity *= 2
    return None


def _windows_liveness_from_probe(
    pid: int,
    *,
    pid_presence,
    open_error: int | None = None,
    exit_query_ok: bool = False,
    exit_code: int | None = None,
) -> bool:
    """Resolve ambiguous Win32 probes using complete PID enumeration."""
    if open_error == 87:  # ERROR_INVALID_PARAMETER: no such PID.
        return False
    if open_error is None and exit_query_ok and type(exit_code) is int and exit_code != 259:  # STILL_ACTIVE
        return False
    # A complete exclusion proves absence even if OpenProcess was denied or
    # GetExitCodeProcess returned STILL_ACTIVE. All other outcomes fail closed.
    return pid_presence(pid) is not False


def windows_process_alive(pid: int) -> bool:
    """Check whether a Windows process has exited, with a fallback for limited access."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("A verified process ID is required")
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD

    # A terminated process object can still be listed while another program
    # holds a handle to it. Its signal state is independent of its exit code.
    handle = kernel.OpenProcess(_SYNCHRONIZE, False, pid)
    if handle:
        try:
            wait_result = kernel.WaitForSingleObject(handle, 0)
            if wait_result in (_WAIT_OBJECT_0, _WAIT_TIMEOUT):
                return wait_result == _WAIT_TIMEOUT
        finally:
            kernel.CloseHandle(handle)

    handle = kernel.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return _windows_liveness_from_probe(
            pid, open_error=ctypes.get_last_error(), pid_presence=_windows_pid_presence,
        )
    try:
        exit_code = wintypes.DWORD()
        query_ok = bool(kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)))
        return _windows_liveness_from_probe(
            pid,
            exit_query_ok=query_ok,
            exit_code=int(exit_code.value) if query_ok else None,
            pid_presence=_windows_pid_presence,
        )
    finally:
        kernel.CloseHandle(handle)


def process_alive(pid: int) -> bool:
    """Read-only PID probe. Unknown/access-denied is treated as still alive."""
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == "nt":
        try:
            return windows_process_alive(pid)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def _linux_boot_time(proc_root: Path = Path("/proc")) -> float | None:
    try:
        for line in (proc_root / "stat").read_text(encoding="ascii").splitlines():
            if line.startswith("btime "):
                value = int(line.split()[1])
                return float(value) if value > 0 else None
    except (OSError, ValueError, IndexError):
        return None
    return None


def _linux_process_start_time(pid: int, proc_root: Path = Path("/proc")) -> float | None:
    """Return a stable Unix creation time from /proc for this boot.

    The value is deterministic for one process (boot time plus its start
    ticks), so a registration can compare it exactly. ``btime`` is truncated
    to whole seconds, which only ever moves the result earlier; that keeps the
    legacy ``updated_at`` comparison on the conservative side.
    """
    try:
        raw = (proc_root / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
        # The command name may contain spaces or parentheses; fields resume
        # after the last ")". starttime is field 22, i.e. index 19 here.
        fields = raw[raw.rindex(")") + 2:].split()
        start_ticks = int(fields[19])
        ticks_per_second = os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, AttributeError):
        return None
    boot_time = _linux_boot_time(proc_root)
    if boot_time is None or start_ticks < 0 or ticks_per_second <= 0:
        return None
    return boot_time + start_ticks / ticks_per_second


def _darwin_process_start_time(pid: int) -> float | None:
    """Return the macOS process creation time (whole seconds) via ps."""
    from calendar import timegm
    from email.utils import parsedate
    import subprocess

    try:
        result = subprocess.run(
            ["/bin/ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True, text=True, timeout=2, check=False,
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    text = " ".join(result.stdout.split())
    if result.returncode != 0 or not text:
        return None
    try:
        parsed = parsedate(text)
        return float(timegm(parsed)) if parsed else None
    except (ValueError, OverflowError):
        return None


def _backend_process_start_time(pid: int) -> float | None:
    """Read a process creation time without requiring the model environment.

    ``None`` means the time is unknown; callers then fall back to the
    conservative PID-only liveness answer.
    """
    if type(pid) is not int or pid <= 0:
        return None
    if sys.platform.startswith("linux"):
        return _linux_process_start_time(pid)
    if sys.platform == "darwin":
        return _darwin_process_start_time(pid)
    if os.name != "nt":
        return None

    import ctypes
    from ctypes import wintypes

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        kernel.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
        kernel.GetProcessTimes.restype = wintypes.BOOL
        handle = kernel.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return None
        try:
            created, exited, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
            if not kernel.GetProcessTimes(
                handle, ctypes.byref(created), ctypes.byref(exited),
                ctypes.byref(kernel_time), ctypes.byref(user_time),
            ):
                return None
            ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
            unix_epoch_ticks = 116_444_736_000_000_000
            return (ticks - unix_epoch_ticks) / 10_000_000 if ticks > unix_epoch_ticks else None
        finally:
            kernel.CloseHandle(handle)
    except (AttributeError, OSError, OverflowError, ValueError, ctypes.ArgumentError):
        return None


def backend_process_alive(
    record: Mapping[str, object], *, pid_checker: Callable[[int], bool] | None = None,
) -> bool:
    """Check the registered backend rather than just the current holder of its PID."""
    pid = record.get("pid")
    if type(pid) is not int or pid <= 0 or not (pid_checker or process_alive)(pid):
        return False

    started_at = _backend_process_start_time(pid)
    if started_at is None:
        return True

    if "process_started_at" in record:
        expected = record["process_started_at"]
        if type(expected) in (int, float) and 0 < expected < float("inf"):
            return started_at == expected
        return True

    # Older registrations record when the backend wrote the file. A process
    # created later could not have written it. Allow for Windows clock granularity.
    registered_at = record.get("updated_at")
    return not (
        type(registered_at) in (int, float) and 0 < registered_at < started_at - 0.05
    )


class ControllerLock:
    """An OS-held lock; a crash releases it without deleting a stale PID file."""
    def __init__(self, directory):
        self.path = Path(directory) / "controller.lock"
        self.handle = None

    def __enter__(self):
        handle = self.path.open("a+b")
        try:
            if self.path.stat().st_size == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            handle.close()
            raise RuntimeError("This installation's Agent Access controller is already running") from error
        self.handle = handle
        return self

    def __exit__(self, *args):
        self.handle.close()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".agent-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Agent Access metadata is too large")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Agent Access metadata must be an object")
    return value


def machine_id() -> str:
    """Return a namespaced identifier, never the platform's raw machine ID."""
    identity = ""
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                identity = str(winreg.QueryValueEx(key, "MachineGuid")[0])
        except OSError:
            pass
    else:
        for name in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                identity = Path(name).read_text(encoding="ascii").strip()
            except OSError:
                continue
            if identity:
                break
    identity = identity or f"{platform.node()}:{uuid.getnode()}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "maestro-workstation:" + identity))


def private_lan_ipv4_addresses() -> tuple[str, ...]:
    """Resolve this computer's hostname locally and keep private IPv4 results.

    This does not probe the network. The result is used only for TLS SANs and
    mDNS endpoint records; callers still filter aliases through the active
    certificate before publishing direct-IP URLs.
    """
    try:
        records = socket.getaddrinfo(
            socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM,
        )
    except OSError:
        return ()
    addresses: set[str] = set()
    for record in records:
        try:
            address = ipaddress.ip_address(record[4][0])
        except (IndexError, TypeError, ValueError):
            continue
        if (
            isinstance(address, ipaddress.IPv4Address)
            and address.is_private
            and not address.is_loopback
            and not address.is_link_local
            and not address.is_multicast
            and not address.is_unspecified
            and not address.is_reserved
        ):
            addresses.add(address.compressed)
    return tuple(sorted(addresses))


class RuntimeState:
    """A stable endpoint configuration; app startup never starts network listeners."""

    def __init__(self, directory: Path, *, app_root: Path | None = None, port: int | None = None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            self.directory.chmod(0o700)
        self.auth = AuthStore(self.directory)
        self.installation_id = str(self.auth.status()["installation_id"])
        self.hostname = "maestro-" + self.installation_id.replace("-", "")[:16] + ".local"
        self.app_root = Path(app_root).resolve() if app_root else None
        self._certificate_ip_addresses: tuple[str, ...] = ()
        self._pinokio_remote_evidence: dict = {}
        self._pinokio_remote_discovery = None
        self._lock = threading.RLock()
        self._config_path = self.directory / "runtime.json"
        self._initialize(port)
        self.auth.set_resource(self.mcp_url)
        self._security_required = bool(self.auth.status()["owner_configured"])
        if self._security_required:
            self.mark_security_configured()
        self._audit_db = self.directory / "audit.sqlite3"
        with closing(sqlite3.connect(self._audit_db)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, time REAL, actor TEXT, action TEXT, status TEXT)")
        os.chmod(self._audit_db, 0o600)

    def _initialize(self, requested_port: int | None) -> None:
        # The backend and controller can start together in separate processes.
        # SQLite releases this initialization lock even after an abrupt exit.
        with self._lock, closing(sqlite3.connect(self.directory / "runtime-lock.sqlite3", timeout=15)) as guard, guard:
            guard.execute("BEGIN IMMEDIATE")
            binding = hashlib.sha256((machine_id() + "|" + os.path.normcase(str(self.app_root))).encode("utf-8")).hexdigest()
            if self._config_path.exists():
                value = read_json(self._config_path)
                if value.get("installation_id") != self.installation_id:
                    raise ValueError("Agent Access installation identity mismatch")
                if type(value.get("port")) is not int or not 1024 <= value["port"] <= 65535:
                    raise ValueError("Invalid Agent Access port")
                if value.get("installation_binding", binding) != binding:
                    raise ValueError("Agent Access settings belong to another installation. Do not copy paired credentials between Main, Dev or workstations.")
                if "installation_binding" not in value:
                    value["installation_binding"] = binding
                    atomic_json(self._config_path, value)
                return
            if requested_port is not None and (type(requested_port) is not int or not 1024 <= requested_port <= 65535):
                raise ValueError("Agent Access port must be between 1024 and 65535")
            initial = requested_port or (53000 + int(self.installation_id.replace("-", "")[:4], 16) % 5000)
            chosen = None
            for candidate in range(initial, min(initial + (1 if requested_port is not None else 64), 65536)):
                with socket.socket() as probe:
                    try:
                        probe.bind(("127.0.0.1", candidate))
                    except OSError:
                        continue
                    chosen = candidate
                    break
            if chosen is None:
                if requested_port is not None:
                    raise OSError("Could not reserve the requested Agent Access port")
                # Windows/Hyper-V can reserve whole high-port blocks. Let the
                # OS choose an available port once, then persist that choice.
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", 0))
                    chosen = probe.getsockname()[1]
            atomic_json(self._config_path, {
                "schema": 1, "installation_id": self.installation_id,
                "workstation_id": machine_id(), "port": chosen,
                "label": ((self.app_root.parent.name if self.app_root.name == "app" else self.app_root.name) if self.app_root else "Maestro")[:64],
                "discovery_enabled": True,
                "installation_binding": binding,
            })

    @property
    def config(self) -> dict:
        return read_json(self._config_path)

    @property
    def security_required(self) -> bool:
        # Default-off installations avoid a SQLite transaction on every image,
        # preview and polling request. Security never resets when MCP is off.
        if not self._security_required and (self.directory / "security.json").exists():
            self._security_required = True
        return self._security_required

    def mark_security_configured(self) -> None:
        atomic_json(self.directory / "security.json", {"owner_configured": True})
        self._security_required = True

    @property
    def port(self) -> int:
        return int(self.config["port"])

    @property
    def origin(self) -> str:
        return f"https://{self.hostname}:{self.port}"

    @property
    def mcp_url(self) -> str:
        return self.origin + "/mcp"

    @property
    def local_url(self) -> str:
        return f"https://127.0.0.1:{self.port}"

    @property
    def allowed_origins(self) -> tuple[str, ...]:
        hosts = [self.hostname, "127.0.0.1", "localhost", "::1"]
        hosts.extend(self._certificate_ip_addresses)
        if self.tailscale_hostname:
            hosts.append(self.tailscale_hostname)
        origins = [f"https://{_format_host(host)}:{self.port}" for host in hosts]
        if self.pinokio_remote_origin:
            origins.append(self.pinokio_remote_origin)
        return tuple(dict.fromkeys(origins))

    @property
    def allowed_authorities(self) -> tuple[str, ...]:
        hosts = [self.hostname, "127.0.0.1", "localhost", "::1"]
        hosts.extend(self._certificate_ip_addresses)
        if self.tailscale_hostname:
            hosts.append(self.tailscale_hostname)
        authorities = [f"{_format_host(host)}:{self.port}" for host in hosts]
        if self.pinokio_remote_origin:
            authorities.append(urlsplit(self.pinokio_remote_origin).netloc)
        return tuple(dict.fromkeys(authorities))

    def refresh_pinokio_remote(self) -> dict:
        """Read Pinokio's published route; never start or configure networking."""
        if self.app_root is None:
            self._pinokio_remote_evidence = {"available": False, "phase": "unsupported", "browser_url": None}
            return self._pinokio_remote_evidence
        from ..pinokio_remote import PinokioRemoteDiscovery
        if self._pinokio_remote_discovery is None:
            self._pinokio_remote_discovery = PinokioRemoteDiscovery(self.app_root)
        self._pinokio_remote_evidence = self._pinokio_remote_discovery.status()
        return self._pinokio_remote_evidence

    @property
    def pinokio_remote_origin(self) -> str | None:
        if self.config.get("pinokio_remote_enabled") is not True or not self.auth.enabled:
            return None
        return _pinokio_web_origin(self._pinokio_remote_evidence)

    def configure_pinokio_remote(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        with self._lock:
            config = self.config
            config["pinokio_remote_enabled"] = enabled
            atomic_json(self._config_path, config)

    def pinokio_remote_status(self, controller: dict | None = None) -> dict:
        controller = controller if controller is not None else read_json(self.directory / "controller.json")
        active_evidence = controller.get("pinokio_remote")
        active_evidence = active_evidence if isinstance(active_evidence, dict) else {}
        evidence = self._pinokio_remote_evidence or active_evidence
        enabled = self.config.get("pinokio_remote_enabled") is True
        origin = _pinokio_web_origin(evidence)
        backend = self.backend()
        ready = bool(
            enabled and self.auth.enabled and origin
            and origin == _pinokio_web_origin(active_evidence)
            and controller.get("status") == "ready" and process_alive(controller.get("pid"))
            and backend.get("ready") and backend_process_alive(backend)
            and backend.get("auth_boundary_version", 0) >= 3
        )
        return {"available": False, "phase": "unsupported", "browser_url": None,
                "node_hostname": None, "dns_name": None, "app_id": None, "reason": None,
                **evidence, "enabled": enabled, "ready": ready,
                "mcp_url": origin + "/mcp" if ready else None}

    @property
    def tailscale_hostname(self) -> str | None:
        config = self.config
        hostname = config.get("tailscale_hostname")
        if config.get("tailscale_enabled") is not True or not _valid_tailscale_hostname(hostname):
            return None
        return hostname

    def configure_tailscale(self, *, enabled: bool, hostname: str | None = None) -> None:
        """Called only after the owner provisions this device's exact certificate."""
        if type(enabled) is not bool or (enabled and not _valid_tailscale_hostname(hostname)):
            raise ValueError("Use this workstation's verified Tailscale hostname")
        with self._lock:
            config = self.config
            config["tailscale_enabled"] = enabled
            if enabled:
                config["tailscale_hostname"] = hostname
            atomic_json(self._config_path, config)

    def tailscale_status(self, controller: dict | None = None) -> dict:
        """Use controller evidence only; polling never runs a CLI or issues TLS."""
        controller = controller if controller is not None else read_json(self.directory / "controller.json")
        evidence = controller.get("tailscale")
        evidence = evidence if isinstance(evidence, dict) else {}
        enabled = self.config.get("tailscale_enabled") is True
        hostname = self.tailscale_hostname
        expected = f"https://{hostname}:{self.port}/mcp" if hostname else None
        alive = controller.get("status") == "ready" and process_alive(controller.get("pid"))
        matching = bool(hostname and evidence.get("hostname") == hostname)
        try:
            expiry = datetime.fromisoformat(evidence.get("expires_at") or "")
            valid = expiry.tzinfo is not None and expiry > datetime.now(timezone.utc)
        except (ValueError, TypeError):
            valid = False
        ready = bool(
            enabled and self.auth.enabled and alive and matching
            and evidence.get("connected") is True
            and evidence.get("certificate_ready") is True
            and evidence.get("mcp_url") == expected
            and valid
        )
        return {
            "enabled": enabled,
            "installed": evidence.get("installed") is True,
            "connected": evidence.get("connected") is True,
            "hostname": hostname or evidence.get("hostname"),
            "certificate_ready": bool(matching and valid and evidence.get("certificate_ready") is True),
            "ready": ready,
            "mcp_url": expected if ready else None,
            "error": evidence.get("error") if isinstance(evidence.get("error"), str) else None,
            "expires_at": evidence.get("expires_at"),
        }

    def configure_certificate_ips(self, ip_addresses) -> None:
        """Install only IPs present in the TLS certificate used by this server."""
        values = set()
        for item in ip_addresses or ():
            try:
                values.add(ipaddress.ip_address(str(item)).compressed)
            except ValueError:
                continue
        self._certificate_ip_addresses = tuple(sorted(values))

    def origin_for_scope(self, scope: dict, *, allow_insecure_remote: bool = False) -> str | None:
        """Return the exact approved endpoint origin represented by an ASGI scope."""
        # Only the authenticated loopback envelope middleware sets this ASGI
        # value. HTTP headers alone never establish a public origin or owner.
        pinokio_origin = scope.get("maestro.pinokio_origin")
        if pinokio_origin is not None:
            return pinokio_origin if pinokio_origin == self.pinokio_remote_origin else None
        scheme = str(scope.get("scheme", "")).lower()
        if scheme not in {"https", "http"}:
            return None
        header_values = [
            value for key, value in scope.get("headers", []) if key.lower() == b"host"
        ]
        if len(header_values) != 1:
            return None
        try:
            authority = header_values[0].decode("latin1")
            parsed = urlsplit(scheme + "://" + authority)
            port = parsed.port
        except (UnicodeError, ValueError):
            return None
        if (
            parsed.username is not None
            or parsed.password is not None
            or not parsed.hostname
            or parsed.path
            or parsed.query
            or parsed.fragment
            or port != self.port
        ):
            return None
        host = parsed.hostname.casefold().rstrip(".")
        loopback_hosts = {"127.0.0.1", "localhost", "::1"}
        allowed_hosts = {self.hostname.casefold(), *loopback_hosts, *self._certificate_ip_addresses}
        if self.tailscale_hostname:
            allowed_hosts.add(self.tailscale_hostname)
        if host not in allowed_hosts:
            return None
        if scheme == "http":
            # Plain HTTP is accepted for direct loopback callers. An optional
            # read-only login landing page may also be served remotely; it
            # contains no credential form and links back to HTTPS.
            peer = str((scope.get("client") or ("", 0))[0])
            try:
                peer_loopback = ipaddress.ip_address(peer).is_loopback
                if not peer_loopback and not allow_insecure_remote:
                    return None
                if peer_loopback and host not in loopback_hosts and not allow_insecure_remote:
                    return None
            except ValueError:
                return None
            if any(key.lower() == b"forwarded" or key.lower().startswith(b"x-forwarded-") for key, _ in scope.get("headers", [])):
                return None
        return f"{scheme}://{_format_host(host)}:{self.port}"

    def canonical_resource(self, resource: str) -> str:
        """Map an exact approved controller/MCP alias to the canonical audience."""
        if not isinstance(resource, str) or len(resource) > 2048 or "?" in resource or "#" in resource:
            raise ValueError("resource must be an approved Maestro MCP URL")
        if self.pinokio_remote_origin and resource == self.pinokio_remote_origin + "/mcp":
            return self.mcp_url
        try:
            parsed = urlsplit(resource)
            port = parsed.port
        except ValueError as error:
            raise ValueError("resource must be an approved Maestro MCP URL") from error
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path != "/mcp"
            or parsed.query
            or parsed.fragment
            or port != self.port
        ):
            raise ValueError("resource must be an approved Maestro MCP URL")
        host = parsed.hostname.casefold().rstrip(".")
        allowed_hosts = {
            self.hostname.casefold(), "127.0.0.1", "localhost", "::1",
            *self._certificate_ip_addresses,
        }
        if self.tailscale_hostname:
            allowed_hosts.add(self.tailscale_hostname)
        if host not in allowed_hosts:
            raise ValueError("resource must be an approved Maestro MCP URL")
        return self.mcp_url

    def lan_endpoint_metadata(self, interface_addresses) -> dict:
        """Return public direct-IP URLs only where this cert has matching SANs."""
        current = set()
        for item in interface_addresses or ():
            try:
                address = ipaddress.ip_address(str(item))
            except ValueError:
                continue
            if (
                isinstance(address, ipaddress.IPv4Address)
                and address.is_private
                and not address.is_loopback
                and not address.is_link_local
                and not address.is_multicast
                and not address.is_unspecified
                and not address.is_reserved
            ):
                current.add(address.compressed)
        usable = sorted(current.intersection(self._certificate_ip_addresses))
        return {
            "certificate_ip_addresses": list(self._certificate_ip_addresses),
            "lan_mcp_urls": [f"https://{address}:{self.port}/mcp" for address in usable],
        }

    def update(self, *, label: str | None = None, discovery_enabled: bool | None = None) -> dict:
        with self._lock:
            value = self.config
            if label is not None:
                self.validate_settings(label=label)
                value["label"] = label.strip()
            if discovery_enabled is not None:
                if not isinstance(discovery_enabled, bool):
                    raise ValueError("discovery_enabled must be a boolean")
                value["discovery_enabled"] = discovery_enabled
            atomic_json(self._config_path, value)
            return value

    @staticmethod
    def validate_settings(
        *, label=None, discovery_enabled=None, enabled=None,
        remote_enabled=None, local_enabled=None,
    ) -> None:
        if isinstance(label, str):
            try:
                label.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ValueError("Use a valid Unicode display name") from error
        if label is not None and (not isinstance(label, str) or not label.strip() or len(label) > 64 or any(ord(c) < 32 for c in label)):
            raise ValueError("Use a display name between 1 and 64 characters")
        if enabled is not None and remote_enabled is not None and enabled != remote_enabled:
            raise ValueError("enabled and remote_enabled must match when both are provided")
        for name, value in (
            ("discovery_enabled", discovery_enabled),
            ("enabled", enabled),
            ("remote_enabled", remote_enabled),
            ("local_enabled", local_enabled),
        ):
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean")

    def register_backend(self, url: str, *, ready: bool, session_id: str, launcher_script: str = "start.js", auth_boundary_version: int = 1) -> None:
        parsed = urlsplit(url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"} or not parsed.port or parsed.username or parsed.query or parsed.fragment:
            raise ValueError("The backend must be this installation's loopback HTTP listener")
        if launcher_script not in {"start.js", "start_sol.js", "start_classic.js"}:
            raise ValueError("Invalid Maestro launcher")
        pid = os.getpid()
        record = {
            "schema": 1, "installation_id": self.installation_id,
            "auth_boundary_version": auth_boundary_version,
            "url": url.rstrip("/"), "pid": pid, "ready": bool(ready),
            "session_id": session_id, "launcher_script": launcher_script, "updated_at": time.time(),
        }
        started_at = _backend_process_start_time(pid)
        if started_at is not None:
            record["process_started_at"] = started_at
        atomic_json(self.directory / "backend.json", record)

    def backend(self) -> dict:
        value = read_json(self.directory / "backend.json")
        if not value:
            return {}
        parsed = urlsplit(str(value.get("url", "")))
        if value.get("installation_id") != self.installation_id or parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"} or not parsed.port:
            raise ValueError("Invalid backend registration")
        return value

    def audit(self, actor: str, action: str, status: str) -> None:
        # Never record request bodies, prompts, paths, tokens or raw exceptions.
        values = (time.time(), str(actor)[:80], str(action)[:160], str(status)[:80])
        with closing(sqlite3.connect(self._audit_db)) as db, db:
            db.execute("INSERT INTO events(time,actor,action,status) VALUES(?,?,?,?)", values)
            db.execute("DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 2000)")

    def events(self, limit: int = 50) -> list[dict]:
        with closing(sqlite3.connect(self._audit_db)) as db, db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (max(1, min(int(limit), 200)),))]

    def public_status(self) -> dict:
        auth = self.auth.status()
        config = self.config
        controller = read_json(self.directory / "controller.json")
        controller_status = controller.get("status", "not_started")
        if controller_status == "ready" and not process_alive(controller.get("pid")):
            controller_status = "stopped"
        backend = self.backend()
        lan_mcp_urls = controller.get("lan_mcp_urls", []) if auth.get("enabled") else []
        tailscale = self.tailscale_status(controller)
        pinokio_remote = self.pinokio_remote_status(controller)
        return {
            **auth, "available": True, "label": config["label"],
            "workstation_id": config["workstation_id"], "controller_url": self.origin,
            "local_setup_url": self.local_url, "mcp_url": self.mcp_url,
            "lan_mcp_urls": lan_mcp_urls,
            "tailscale": tailscale,
            "pinokio_remote": pinokio_remote,
            "preferred_mcp_url": pinokio_remote["mcp_url"] or tailscale["mcp_url"] or self.mcp_url,
            "controller_status": controller_status,
            "certificate_sha256": controller.get("certificate_sha256", ""),
            "discovery_status": controller.get("discovery_status", "disabled"),
            "backend_online": bool(backend.get("ready") and backend_process_alive(backend)),
        }


def _pinokio_web_origin(evidence: dict) -> str | None:
    """MCP shares only a verified root web route, never an inferred port."""
    if evidence.get("available") is not True or evidence.get("phase") != "ready":
        return None
    try:
        url = urlsplit(evidence.get("browser_url") or "")
        port = url.port
        if (url.scheme != "https" or not _valid_tailscale_hostname(url.hostname)
                or url.username is not None or url.password is not None
                or url.path not in {"", "/"} or url.fragment
                or port is not None and not 1 <= port <= 65535):
            return None
        return "https://" + url.netloc
    except (ValueError, TypeError):
        return None


def _format_host(host: str) -> str:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    return f"[{address.compressed}]" if isinstance(address, ipaddress.IPv6Address) else address.compressed


def _valid_tailscale_hostname(value) -> bool:
    if not isinstance(value, str) or len(value) > 253 or value != value.lower():
        return False
    labels = value.split(".")
    return len(labels) >= 4 and labels[-2:] == ["ts", "net"] and all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
        for label in labels
    )
