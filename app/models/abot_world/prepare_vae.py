"""Safely convert the official Wan 2.2 VAE checkpoint to safetensors.

The public ABot-World repository distributes this dependency as a PyTorch
state dict. Loading it with weights_only=True avoids executing pickle
globals; the converted file stays beside the downloaded source checkpoint.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import threading

import torch
from safetensors import safe_open
from safetensors.torch import save_file


OFFICIAL_SOURCE = "acvlab/ABot-World-0-5-5B-Iris"
OFFICIAL_REVISION = "d2a58150d2362d36bbbe30093a6120e688707280"
OFFICIAL_VAE_SHA256 = "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"
_CONVERT_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_converted(path: Path) -> None:
    if path.stat().st_size <= 0:
        raise ValueError("Converted Wan 2.2 VAE safetensors file is empty.")
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        metadata = reader.metadata() or {}
        if (
            metadata.get("source") != f"{OFFICIAL_SOURCE}@{OFFICIAL_REVISION}"
            or metadata.get("source_sha256") != OFFICIAL_VAE_SHA256
            or metadata.get("license") != "Apache-2.0"
        ):
            raise ValueError("Existing VAE safetensors file does not record the pinned official source.")
        keys = reader.keys()
        if not keys:
            raise ValueError("Converted VAE safetensors file has an invalid tensor inventory.")


def convert_official_vae(source: str | os.PathLike[str]) -> Path:
    """Convert the pinned, Apache-2.0 VAE state dict without unsafe unpickling."""
    source_path = Path(source).expanduser().resolve(strict=True)
    if source_path.name != "Wan2.2_VAE.pth" or not source_path.is_file():
        raise ValueError("Expected the official Wan2.2_VAE.pth checkpoint.")
    destination = source_path.with_name("Wan2.2_VAE.official.safetensors")
    with _CONVERT_LOCK:
        if destination.is_file():
            _validate_converted(destination)
            return destination
        if source_path.stat().st_size != 2_818_839_170 or _sha256(source_path) != OFFICIAL_VAE_SHA256:
            raise ValueError(
                "Wan2.2_VAE.pth does not match the pinned public Apache-2.0 checkpoint."
            )
        state = torch.load(
            source_path,
            weights_only=True,
            mmap=True,
            map_location="cpu",
        )
        if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
            state = state["state_dict"]
        if (
            not isinstance(state, dict)
            or not state
            or any(not isinstance(key, str) or not torch.is_tensor(value) for key, value in state.items())
        ):
            raise ValueError("Official Wan 2.2 VAE file does not contain a tensor state dict.")
        tensors = {
            key.removeprefix("module."): value.detach().cpu().contiguous()
            for key, value in state.items()
        }
        if len(tensors) != len(state):
            raise ValueError("Official Wan 2.2 VAE contains duplicate keys after prefix normalization.")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=str(destination.parent), prefix=".Wan2.2_VAE.", suffix=".partial", delete=False
            ) as stream:
                temporary = Path(stream.name)
            save_file(
                tensors,
                str(temporary),
                metadata={
                    "source": f"{OFFICIAL_SOURCE}@{OFFICIAL_REVISION}",
                    "source_sha256": OFFICIAL_VAE_SHA256,
                    "license": "Apache-2.0",
                },
            )
            with safe_open(str(temporary), framework="pt", device="cpu") as reader:
                metadata = reader.metadata() or {}
                if (
                    metadata.get("source") != f"{OFFICIAL_SOURCE}@{OFFICIAL_REVISION}"
                    or metadata.get("source_sha256") != OFFICIAL_VAE_SHA256
                    or metadata.get("license") != "Apache-2.0"
                ):
                    raise ValueError("Converted VAE source metadata is incomplete.")
                if set(reader.keys()) != set(tensors):
                    raise ValueError("Converted VAE tensor inventory is incomplete.")
                for key, value in tensors.items():
                    if reader.get_slice(key).get_shape() != list(value.shape):
                        raise ValueError(f"Converted VAE tensor shape differs for {key}.")
            os.replace(temporary, destination)
            _validate_converted(destination)
            return destination
        finally:
            del state, tensors
            if temporary is not None:
                temporary.unlink(missing_ok=True)


__all__ = ["convert_official_vae"]
