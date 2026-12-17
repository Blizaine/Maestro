"""Pinned, shared Hugging Face assets for the Ideogram 4.6 variants."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from threading import Lock

REPO_ID = "ideogram-ai/Ideogram-4.6-dev-fp8"
REVISION = "ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72"
BUNDLE_RELATIVE_PATH = "ideogram46/ideogram46_dev_fp8"
INT8_REPO_ID = "DeepBeepMeep/Ideogram4"
INT8_REVISION = "b3fc2722c42724ea6924a46e0d7d8e55762d42f5"
INT8_FILENAME = "Ideogram4_6_Transformer_int8_convrot.safetensors"
INT8_SIZE = 9_588_249_800
INT8_SHA256 = "9b709450ac1f4f5fb57ad04939a45202fdd3c7c06ec5041fe57619773619bd34"

# Keep this list restricted to files the model needs. It is also the exact
# model-owned deletion manifest; Hugging Face's local metadata is not included.
BUNDLE_FILES: tuple[str, ...] = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)
FP8_CHECKPOINT_FILES = tuple(
    path for path in BUNDLE_FILES if path.startswith("transformer/") and not path.endswith("config.json")
)
SHARED_BUNDLE_FILES = tuple(path for path in BUNDLE_FILES if path not in FP8_CHECKPOINT_FILES)

_CONNECT_ACCOUNT = (
    "Use Pinokio Settings → Logins → Hugging Face to connect the account "
    "that has access to Ideogram 4.6 Dev FP8, then retry. "
    "For a standalone install, run `hf auth login`."
)
_DOWNLOAD_LOCK = Lock()


def bundle_root() -> Path:
    """Return Maestro's configured download location for this bundle."""
    from shared.utils import files_locator as fl

    return Path(fl.get_download_location(BUNDLE_RELATIVE_PATH))


def get_bundle_path(root: str | Path | None = None) -> Path:
    """Resolve a supplied bundle directory or the configured default."""
    return Path(root) if root is not None else bundle_root()


def bundle_asset_paths(root: str | Path | None = None, *, int8: bool = False, owned_only: bool = False) -> tuple[Path, ...]:
    """List one variant's assets, excluding shared assets in use when deleting."""
    base = get_bundle_path(root)
    checkpoint_files = (INT8_FILENAME,) if int8 else FP8_CHECKPOINT_FILES
    other_files = FP8_CHECKPOINT_FILES if int8 else (INT8_FILENAME,)
    shared_files = SHARED_BUNDLE_FILES
    if owned_only and any((base / name).is_file() for name in other_files):
        shared_files = ()
    return tuple(base / name for name in (*shared_files, *checkpoint_files))


def is_bundle_ready(root: str | Path | None = None, *, int8: bool = False) -> bool:
    """Check required files by metadata only, without reading large weights."""
    base = get_bundle_path(root)
    if not all(path.is_file() for path in bundle_asset_paths(base, int8=int8)):
        return False
    try:
        return not int8 or (base / INT8_FILENAME).stat().st_size == INT8_SIZE
    except FileNotFoundError:
        return False


@lru_cache(maxsize=4)
def _int8_digest(path: Path, size: int, modified_ns: int) -> str:
    del size, modified_ns
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_int8_checkpoint(root: str | Path | None = None) -> Path:
    """Verify the pinned transformer before loading it."""
    path = (get_bundle_path(root) / INT8_FILENAME).resolve()
    stat = path.stat()
    if stat.st_size != INT8_SIZE or _int8_digest(path, stat.st_size, stat.st_mtime_ns) != INT8_SHA256:
        raise ValueError("The Ideogram 4.6 INT8 transformer failed checksum verification.")
    return path


def _check_cancelled() -> None:
    """Honor Maestro's active download cancellation scope when available."""
    try:
        from services.download_control import check_download_cancelled
    except ImportError:
        return
    check_download_cancelled()


def _access_error_message(error: BaseException) -> str | None:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        error_type = type(current).__name__
        if error_type == "LocalTokenNotFoundError":
            return f"Maestro needs a Hugging Face sign-in to download Ideogram 4.6. {_CONNECT_ACCOUNT}"
        response = getattr(current, "response", None)
        status_code = getattr(response, "status_code", None)
        if error_type == "GatedRepoError" or status_code == 403:
            return (
                "Hugging Face denied access to the Ideogram 4.6 Dev FP8 files. "
                "Use Grant access on the model page. If access is already granted, "
                "check that the connected account and token can read gated models. "
                + _CONNECT_ACCOUNT
            )
        if status_code == 401:
            return (
                "Hugging Face rejected the saved sign-in for Ideogram 4.6. "
                "Reconnect the account with model access in Pinokio Settings → Logins → Hugging Face, then retry. "
                "For a standalone install, refresh your Hugging Face sign-in and retry."
            )
        current = current.__cause__ or current.__context__
    return None


def download_bundle(root: str | Path | None = None, *, int8: bool = False) -> Path:
    """Download only the pinned model assets, using the saved HF credential."""
    destination = get_bundle_path(root)
    with _DOWNLOAD_LOCK:
        official_files = SHARED_BUNDLE_FILES if int8 else BUNDLE_FILES
        if not all((destination / name).is_file() for name in official_files):
            _check_cancelled()
            destination.mkdir(parents=True, exist_ok=True)
            from huggingface_hub import snapshot_download

            try:
                snapshot_download(
                    repo_id=REPO_ID,
                    revision=REVISION,
                    local_dir=str(destination),
                    allow_patterns=list(official_files),
                    token=True,
                )
            except Exception as error:
                message = _access_error_message(error)
                if message is not None:
                    raise PermissionError(message) from None
                raise
            if not all((destination / name).is_file() for name in official_files):
                raise RuntimeError("The Ideogram 4.6 download finished without all required official model assets.")

        if int8:
            try:
                verify_int8_checkpoint(destination)
            except (FileNotFoundError, ValueError):
                from huggingface_hub import hf_hub_download

                _check_cancelled()
                hf_hub_download(
                    repo_id=INT8_REPO_ID,
                    revision=INT8_REVISION,
                    filename=INT8_FILENAME,
                    local_dir=str(destination),
                    force_download=(destination / INT8_FILENAME).is_file(),
                )
                verify_int8_checkpoint(destination)

        _check_cancelled()
        return destination
