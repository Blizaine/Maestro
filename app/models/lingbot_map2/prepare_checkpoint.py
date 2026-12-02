"""Prepare an official LingBot-Map 2.0 Base Streaming download for WanGP.

    python -m models.lingbot_map2.prepare_checkpoint path/to/base-streaming path/to/ckpts

Input files: config.json and model_weights.pt. WanGP's --save-quantized --convrot --test produces the INT8 checkpoint from the BF16 file.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import torch
from safetensors import safe_open

from .settings import ARCH, CONFIG_FILE

SOURCE = "robbyant/lingbot-map-v2-base-streaming"
REVISION = "49d6f80be737cdedfb59240b2739fdd71d1cda0a0"
SHA256 = "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27"
CONFIG_SHA256 = "e42d91271d05bf28e87f224713f2848af6d6b23ce70f94e06117c216b6e8f491"


def prepare(source, destination, *, config_path=None):
    """Safely convert the pinned official .pt checkpoint into a cached BF16 safetensors file."""
    source = Path(source)
    original = source / "model_weights.pt" if source.is_dir() else source
    config_file = Path(config_path) if config_path is not None else (source / "config.json" if source.is_dir() else source.parent / "config.json")
    config = config_file.read_bytes()
    digest = hashlib.sha256()
    with original.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    config_digest = hashlib.sha256(config).hexdigest()
    source_digest = digest.hexdigest()
    settings = json.loads(config)
    if (source_digest != SHA256 or config_digest != CONFIG_SHA256 or settings.get("sha256") != SHA256
            or settings.get("architecture") != "dinov3_vitl16_causal24" or settings.get("training_mode") != "causal"
            or settings.get("spatial_rope") != "max" or settings.get("scale_frames") != 8
            or settings.get("sliding_window") != 64 or settings.get("camera_iterations") != 4):
        raise ValueError("Expected the official Base Streaming checkpoint and its matching configuration.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"{ARCH}_bf16.safetensors"
    if output.is_file():
        try:
            with safe_open(output, framework="pt", device="cpu") as reader:
                metadata = reader.metadata() or {}
            if metadata.get("source_sha256") == SHA256 and metadata.get("config_sha256") == CONFIG_SHA256:
                (destination / ARCH / CONFIG_FILE).write_bytes(config)
                return output
        except (OSError, ValueError):
            pass

    state = torch.load(original, weights_only=True, mmap=True, map_location="cpu")
    keys = [key for key in state if not key.endswith(".bias_mask")]
    def converted(key):
        tensor = state[key]
        if key + "_mask" in state:
            tensor = tensor * state[key + "_mask"]  # released DINOv3 LinearKMaskedBias
        return tensor.to(torch.float32 if key.endswith(".periods") else torch.bfloat16).contiguous()

    metadata = {"source_sha256": SHA256, "source": SOURCE, "source_revision": REVISION,
                "config_sha256": CONFIG_SHA256,
                "license": "CC BY-NC 4.0; see upstream third-party notices"}
    header = {"__metadata__": metadata}
    offset = 0
    for key in keys:
        tensor = state[key]
        fp32 = key.endswith(".periods")  # the DINOv3 positional frequency buffer
        end = offset + tensor.numel() * (4 if fp32 else 2)
        header[key] = {"dtype": "F32" if fp32 else "BF16", "shape": list(tensor.shape), "data_offsets": [offset, end]}
        offset = end
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    folder = destination / ARCH
    folder.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=destination, suffix=".partial", delete=False)
    try:
        with temporary as f:
            f.write(struct.pack("<Q", len(data)))
            f.write(data)
            for key in keys:
                f.write(memoryview(converted(key).view(torch.uint8).numpy()).cast("B"))
        with safe_open(temporary.name, framework="pt", device="cpu") as reader:
            if set(reader.keys()) != set(keys):
                raise ValueError("The exported tensor inventory is incomplete.")
            for key in keys:
                stored, expected = reader.get_tensor(key), converted(key)
                if stored.dtype != expected.dtype or not torch.equal(stored, expected):
                    raise ValueError(f"The exported tensor differs: {key}")
            del stored, expected
        os.replace(temporary.name, output)
        (folder / CONFIG_FILE).write_bytes(config)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(prepare(args.source, args.destination))
