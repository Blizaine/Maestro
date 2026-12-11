"""Fetch and cache the checksum-pinned WanGP source used by the MAGI worker."""

from __future__ import annotations

import ast
import hashlib
import os
import shutil
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable


WAN_GP_REVISION = "4f8d5edd93eca2d4f0474d9c21fa913c8ced3fa4"
WAN_GP_ARCHIVE_BYTES = 46_652_145
WAN_GP_ARCHIVE_SHA256 = "bf7dc641d1e0c9e6ddf06316beeb8e18360e330599db86e6faab63084de96eb6"
WAN_GP_ARCHIVE_URL = (
    "https://codeload.github.com/deepbeepmeep/WanGP/zip/" + WAN_GP_REVISION
)
WAN_GP_SOURCE_DIR = f"WanGP-{WAN_GP_REVISION}"
WAN_GP_SOURCE_CACHE_VERSION = 2

_MODULE_SEEDS = (
    "mmgp.offload",
    "mmgp.runtime",
    "mmgp.expert_compute",
    "mmgp.cuda_graphs",
    "models.magi2.magi2_model",
    "models.magi_human.magi_human_model",
    "models.moss_image.text_encoder",
    "models.wan.modules.vae2_2",
    "inference.model.sa_audio",
    "inference.pipeline.scheduler_unipc",
    "inference.pipeline.video_process",
)
_SPECIAL_SHARED_DATA_PREFIXES = (
    "shared/kernels/",
    "shared/sol_attn/",
    "shared/triton_runtime/",
)


def default_cache_root() -> Path:
    override = os.environ.get("MAESTRO_MAGI_CACHE", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "cache" / "magi2"


def _digest(path: Path, *, progress: Callable[[str, int, int], None] | None = None) -> str:
    digest = hashlib.sha256()
    size = path.stat().st_size
    read = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            read += len(block)
            if progress:
                progress("Verifying pinned MAGI source", read, size)
    return digest.hexdigest()


def _download_archive(
    destination: Path,
    *,
    progress: Callable[[str, int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > WAN_GP_ARCHIVE_BYTES:
        partial.unlink()
        offset = 0
    headers = {"User-Agent": "Maestro-MAGI-runtime/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(WAN_GP_ARCHIVE_URL, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not download the pinned WanGP source: {error}") from error
    with response:
        append = offset > 0 and getattr(response, "status", None) == 206
        if not append:
            offset = 0
        mode = "ab" if append else "wb"
        downloaded = offset
        with partial.open(mode) as output:
            while True:
                if cancelled and cancelled():
                    raise RuntimeError("MAGI source download was cancelled")
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
                downloaded += len(block)
                if progress:
                    progress("Downloading pinned WanGP source", downloaded, WAN_GP_ARCHIVE_BYTES)
    actual_size = partial.stat().st_size
    if actual_size != WAN_GP_ARCHIVE_BYTES:
        raise RuntimeError(
            f"Pinned WanGP source size mismatch: expected {WAN_GP_ARCHIVE_BYTES:,} bytes, "
            f"received {actual_size:,}. The partial download is retained for resume."
        )
    digest = _digest(partial, progress=progress)
    if digest != WAN_GP_ARCHIVE_SHA256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            "Pinned WanGP source checksum mismatch; the downloaded archive was discarded."
        )
    partial.replace(destination)


def _module_map(archive: zipfile.ZipFile) -> tuple[str, dict[str, str]]:
    root = f"{WAN_GP_SOURCE_DIR}/"
    modules: dict[str, str] = {}
    for info in archive.infolist():
        name = info.filename
        if info.is_dir() or not name.startswith(root) or not name.endswith(".py"):
            continue
        relative = name[len(root):]
        if relative.startswith("models/magi_human/upstream/"):
            relative = relative[len("models/magi_human/upstream/"):]
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts:
            continue
        parts = list(path.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        if not parts:
            continue
        modules[".".join(parts)] = name
    return root, modules


def _resolve_imports(
    archive: zipfile.ZipFile,
    root: str,
    modules: dict[str, str],
) -> set[str]:
    selected: set[str] = set()
    pending = list(_MODULE_SEEDS)

    def resolve(name: str) -> str | None:
        if name in modules:
            return name
        prefix = name + "."
        return next((candidate for candidate in modules if candidate.startswith(prefix)), None)

    while pending:
        module = pending.pop()
        if module in selected or module not in modules:
            continue
        selected.add(module)
        source = archive.read(modules[module])
        try:
            tree = ast.parse(source, filename=modules[module])
        except (SyntaxError, ValueError):
            continue
        current_path = PurePosixPath(modules[module][len(root):])
        package = module if current_path.name == "__init__.py" else module.rpartition(".")[0]
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = package.split(".") if package else []
                    base_parts = parts[: max(0, len(parts) - node.level + 1)]
                    if base:
                        base_parts.extend(base.split("."))
                    base = ".".join(base_parts)
                if base:
                    targets.append(base)
                    targets.extend(
                        f"{base}.{alias.name}"
                        for alias in node.names
                        if alias.name != "*"
                    )
            for target in targets:
                if target == "wgp" or target.startswith("wgp."):
                    # The only MAGI-side import of the app launcher is guarded by
                    # save_quantized, which this adapter rejects before loading.
                    continue
                local = resolve(target)
                if local and local not in selected:
                    pending.append(local)
    return selected


def _selected_archive_names(archive: zipfile.ZipFile) -> set[str]:
    root, modules = _module_map(archive)
    module_names = _resolve_imports(archive, root, modules)
    selected = {modules[name] for name in module_names}

    for info in archive.infolist():
        name = info.filename
        if info.is_dir() or not name.startswith(root):
            continue
        relative = name[len(root):]
        if relative in {
            "LICENSE.txt",
            "mmgp/LICENSE.md",
            "models/magi2/LICENSE",
            "models/moss_image/LICENSE",
            "models/moss_image/NOTICE",
            "models/magi_human/configs/magi_human_distill.json",
            "mmgp/graph_loop_step.cu",
            "mmgp/graph_loop_step.fatbin",
        }:
            selected.add(name)
            continue
        if relative.startswith("mmgp/allocator/") and relative.endswith((".cpp", ".dll", ".so")):
            selected.add(name)
        elif any(relative.startswith(prefix) for prefix in _SPECIAL_SHARED_DATA_PREFIXES):
            selected.add(name)
    return selected


def _extract_source(archive_path: Path, source_dir: Path) -> None:
    staging = source_dir.with_name(source_dir.name + ".stage-" + uuid.uuid4().hex)
    staging.mkdir(parents=True, exist_ok=False)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Pinned WanGP source archive failed ZIP validation at {bad_member}")
            root = f"{WAN_GP_SOURCE_DIR}/"
            selected = _selected_archive_names(archive)
            for name in selected:
                if not name.startswith(root):
                    continue
                relative = PurePosixPath(name[len(root):])
                if relative.is_absolute() or ".." in relative.parts:
                    raise RuntimeError(f"Unsafe path in pinned WanGP archive: {name}")
                target = staging.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        required = (
            staging / "mmgp" / "offload.py",
            staging / "mmgp" / "expert_compute.py",
            staging / "models" / "magi2" / "magi2_model.py",
            staging / "models" / "magi_human" / "magi_human_model.py",
            staging / "models" / "wan" / "modules" / "vae2_2.py",
            staging / "shared" / "utils" / "files_locator.py",
            staging / "LICENSE.txt",
        )
        missing = [str(path.relative_to(staging)) for path in required if not path.is_file()]
        if missing:
            raise RuntimeError("Pinned WanGP source extraction omitted required modules: " + ", ".join(missing))
        marker = staging / ".maestro-source-ready"
        marker.write_text(
            f"revision={WAN_GP_REVISION}\nsha256={WAN_GP_ARCHIVE_SHA256}\nselection={WAN_GP_SOURCE_CACHE_VERSION}\n",
            encoding="utf-8",
        )
        if source_dir.exists():
            stale = source_dir.with_name(source_dir.name + ".stale-" + uuid.uuid4().hex)
            source_dir.replace(stale)
        staging.replace(source_dir)
    except Exception:
        if staging.exists():
            expected_parent = source_dir.parent.resolve()
            if staging.parent.resolve() != expected_parent:
                raise RuntimeError(f"Refusing to remove MAGI staging folder outside its cache: {staging}")
            shutil.rmtree(staging)
        raise


def _source_ready(source_dir: Path) -> bool:
    marker = source_dir / ".maestro-source-ready"
    if not marker.is_file():
        return False
    try:
        text = marker.read_text(encoding="utf-8")
    except OSError:
        return False
    return (
        f"revision={WAN_GP_REVISION}" in text
        and f"sha256={WAN_GP_ARCHIVE_SHA256}" in text
        and f"selection={WAN_GP_SOURCE_CACHE_VERSION}" in text
        and (source_dir / "models" / "magi2" / "magi2_model.py").is_file()
        and (source_dir / "mmgp" / "expert_compute.py").is_file()
    )


def ensure_pinned_source(
    cache_root: str | Path | None = None,
    *,
    archive_hint: str | Path | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Return the exact source tree, downloading and verifying it when absent."""
    cache = Path(cache_root).expanduser().resolve() if cache_root else default_cache_root()
    source_dir = cache / "source" / WAN_GP_SOURCE_DIR
    if _source_ready(source_dir):
        return source_dir

    from filelock import FileLock, Timeout

    cache.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(cache / "source.lock"))
    while True:
        if cancelled and cancelled():
            raise RuntimeError("MAGI source setup was cancelled")
        try:
            lock.acquire(timeout=0.2)
            break
        except Timeout:
            continue
    try:
        if _source_ready(source_dir):
            return source_dir
        archive_path = cache / "source" / f"{WAN_GP_SOURCE_DIR}.zip"
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        hinted = Path(archive_hint).expanduser().resolve() if archive_hint else None
        if hinted is None:
            hinted_text = os.environ.get("MAESTRO_MAGI_SOURCE_ARCHIVE", "").strip()
            hinted = Path(hinted_text).expanduser().resolve() if hinted_text else None
        if hinted and hinted.is_file():
            if hinted.stat().st_size != WAN_GP_ARCHIVE_BYTES or _digest(hinted, progress=progress) != WAN_GP_ARCHIVE_SHA256:
                raise RuntimeError("The supplied WanGP source archive does not match the pinned source checksum.")
            if hinted != archive_path:
                shutil.copyfile(hinted, archive_path)
        elif not archive_path.is_file() or archive_path.stat().st_size != WAN_GP_ARCHIVE_BYTES:
            _download_archive(archive_path, progress=progress, cancelled=cancelled)
        elif _digest(archive_path, progress=progress) != WAN_GP_ARCHIVE_SHA256:
            archive_path.unlink()
            _download_archive(archive_path, progress=progress, cancelled=cancelled)
        _extract_source(archive_path, source_dir)
        if not _source_ready(source_dir):
            raise RuntimeError("Pinned WanGP source cache did not pass its readiness check.")
        return source_dir
    finally:
        lock.release()
