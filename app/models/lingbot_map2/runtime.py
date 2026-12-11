"""MMGP 4.0 device lookup for LingBot's local inference adapter."""

from __future__ import annotations

import torch


class _RuntimeFallback:
    @staticmethod
    def execution_device(module):
        forced = getattr(module, "_force_device", None)
        if forced is not None:
            return torch.device(forced)
        if torch.cuda.is_available():
            return torch.device("cuda")
        for tensor in (*module.parameters(), *module.buffers()):
            if not tensor.is_meta:
                return tensor.device
        return torch.device("cpu")


try:
    from mmgp import runtime as runtime
except ImportError:  # Maestro's bundled MMGP 4.0 exposes no state-ring runtime.
    runtime = _RuntimeFallback()
