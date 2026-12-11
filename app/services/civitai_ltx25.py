"""Validate the native LTX-2.5 transformer layout before Civitai installation."""

from __future__ import annotations

import re

_BLOCK_COUNT = 48
_DENSE_DTYPES = {"BF16", "F16", "F32"}


def validate_ltx25_header(header: dict) -> str:
    """Accept complete dense or native INT8 ConvRot LTX-2.5 transformers."""
    tensors = {
        name.removeprefix("model.diffusion_model.").removeprefix("diffusion_model."): tensor
        for name, tensor in header.items() if name != "__metadata__"
    }
    block_ids = {
        int(match[1]) for name in tensors if (match := re.match(r"transformer_blocks\.(\d+)\.", name))
    }
    if block_ids != set(range(_BLOCK_COUNT)):
        raise ValueError("This file does not contain a complete 48-block LTX-2.5 transformer.")
    # In 2.5 the video MLP uses bias-free linear layers. The older LTX
    # layouts share the attention width, but retain these two biases.
    if any(
        f"transformer_blocks.{block}.ff.net.{layer}.bias" in tensors
        for block in block_ids for layer in ("0.proj", "2")
    ):
        raise ValueError("The checkpoint contains LTX-2/2.3 video MLP biases. Choose an LTX-2.5 checkpoint.")

    metadata = header.get("__metadata__") or {}
    is_convrot = (
        metadata.get("quantization_format") == "int8_convrot"
        and metadata.get("convrot_format") == "comfy_quant_v1"
    )
    allowed = _DENSE_DTYPES | ({"I8", "U8"} if is_convrot else set())
    if any(tensor.get("dtype") not in allowed for tensor in tensors.values()):
        raise ValueError("LTX-2.5 import supports dense and native INT8 ConvRot SafeTensors.")

    expected = {
        "patchify_proj.weight": (4096, 128),
        "audio_patchify_proj.weight": (2048, 128),
        "proj_out.weight": (128, 4096),
        "audio_proj_out.weight": (128, 2048),
        "adaln_single.emb.timestep_embedder.linear_1.weight": (4096, 256),
    }
    block_linears = {
        "attn1.to_q.weight": (4096, 4096),
        "audio_attn1.to_q.weight": (2048, 2048),
        "ff.net.0.proj.weight": (16384, 4096),
        "ff.net.2.weight": (4096, 16384),
        "audio_ff.net.0.proj.weight": (8192, 2048),
        "audio_ff.net.2.weight": (2048, 8192),
    }
    for block in range(_BLOCK_COUNT):
        expected.update({f"transformer_blocks.{block}.{name}": shape for name, shape in block_linears.items()})
    for name, shape in expected.items():
        tensor = tensors.get(name) or {}
        if tuple(tensor.get("shape") or ()) != shape:
            raise ValueError(f"LTX-2.5 transformer is missing or has an incompatible tensor: {name}.")
        if tensor.get("dtype") == "I8":
            prefix = name.removesuffix(".weight")
            marker = tensors.get(f"{prefix}.comfy_quant") or {}
            scale = tensors.get(f"{prefix}.weight_scale") or {}
            if marker.get("dtype") != "U8" or tuple(scale.get("shape") or ()) not in {(shape[0],), (shape[0], 1)}:
                raise ValueError(f"LTX-2.5 INT8 tensor is missing ConvRot metadata: {name}.")
        elif tensor.get("dtype") not in _DENSE_DTYPES:
            raise ValueError(f"Unsupported LTX-2.5 weight dtype: {name}.")
    return "int8_convrot" if is_convrot else "dense"
