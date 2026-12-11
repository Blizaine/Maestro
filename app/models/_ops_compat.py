"""Select Maestro's shared operation kernels or the model-local eager fallback."""

import inspect
from functools import lru_cache

try:
    from shared.kernels import ops as ops
except ImportError:  # pragma: no cover - selected in Maestro 4.3.0
    from models import _wangp_ops_fallback as ops


@lru_cache(maxsize=256)
def supports_keyword(function, name):
    """Whether an installed helper accepts a keyword across Maestro versions."""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
