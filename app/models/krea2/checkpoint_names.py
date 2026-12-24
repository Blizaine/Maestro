"""Shared, lightweight key mapping for Krea transformer checkpoint tensors."""

_TRANSFORMER_PREFIX = "model.diffusion_model."


def normalize_transformer_keys(tensors):
    if not any(key.startswith(_TRANSFORMER_PREFIX) for key in tensors):
        return tensors
    normalized = {}
    for key, value in tensors.items():
        name = key.removeprefix(_TRANSFORMER_PREFIX)
        if name in normalized:
            raise ValueError(f"Ambiguous Krea transformer tensor {name}")
        normalized[name] = value
    return normalized
