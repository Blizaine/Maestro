# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0
"""MMGP runtime lookups compatible with Maestro's bundled MMGP 4.0."""

from __future__ import annotations

from contextlib import nullcontext

import torch


class _RuntimeFallback:
    @staticmethod
    def execution_device(module):
        forced = getattr(module, "_force_device", None)
        if forced is not None:
            return torch.device(forced)
        for tensor in (*module.parameters(), *module.buffers()):
            if not tensor.is_meta:
                return tensor.device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _CudaGraphsFallback:
    @staticmethod
    def scope(*args, **kwargs):
        return nullcontext()

    @staticmethod
    def is_enabled(module):
        return False

    @staticmethod
    def invalidate(*args, **kwargs):
        return None


try:
    from mmgp import runtime as runtime
except ImportError:  # Maestro MMGP 4.0 predates mmgp.runtime.
    runtime = _RuntimeFallback()

try:
    from mmgp import cuda_graphs as cuda_graphs
except ImportError:  # The legacy path runs eagerly.
    cuda_graphs = _CudaGraphsFallback()
