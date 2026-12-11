"""Pinned Hugging Face assets for the Ideogram 4.6 FP8 model bundle."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

REPO_ID = "ideogram-ai/Ideogram-4.6-dev-fp8"
REVISION = "ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72"
BUNDLE_RELATIVE_PATH = "ideogram46/ideogram46_dev_fp8"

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


def bundle_asset_paths(root: str | Path | None = None) -> tuple[Path, ...]:
    """Return the exact asset paths owned by this model under ``root``."""
    base = get_bundle_path(root)
    return tuple(base.joinpath(*relative_path.split("/")) for relative_path in BUNDLE_FILES)


def is_bundle_ready(root: str | Path | None = None) -> bool:
    """Check required files by metadata only, without reading large weights."""
    return all(path.is_file() for path in bundle_asset_paths(root))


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


def download_bundle(root: str | Path | None = None) -> Path:
    """Download only the pinned model assets, using the saved HF credential."""
    destination = get_bundle_path(root)
    with _DOWNLOAD_LOCK:
        if is_bundle_ready(destination):
            return destination

        _check_cancelled()
        destination.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download

        try:
            snapshot_download(
                repo_id=REPO_ID,
                revision=REVISION,
                local_dir=str(destination),
                allow_patterns=list(BUNDLE_FILES),
                token=True,
            )
        except Exception as error:
            message = _access_error_message(error)
            if message is not None:
                raise PermissionError(message) from None
            raise

        _check_cancelled()
        if not is_bundle_ready(destination):
            raise RuntimeError("The Ideogram 4.6 FP8 download finished without all required model assets.")
        return destination
