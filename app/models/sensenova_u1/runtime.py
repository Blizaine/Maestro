# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0
"""MMGP runtime helpers with a legacy path for SenseNova's token table."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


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


class _CPUResidentEmbedding(nn.Embedding):
    """An embedding whose large weight stays outside MMGP's CUDA traversal."""

    @property
    def weight(self):
        return object.__getattribute__(self, "_cpu_weight")

    def forward(self, input):
        source_device = input.device
        indices = input.to(device=self.weight.device)
        result = F.embedding(
            indices,
            self.weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )
        return result.to(device=source_device)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        weight = self.weight if keep_vars else self.weight.detach()
        destination[prefix + "weight"] = weight


def legacy_lookup_on_cpu(*modules):
    """Apply v4.4's CPU embedding behavior to plain embeddings under MMGP 4.0."""
    for module in modules:
        if isinstance(module, _CPUResidentEmbedding):
            continue
        if not isinstance(module, nn.Embedding):
            raise TypeError(
                "Legacy MMGP CPU lookup supports nn.Embedding modules only; "
                f"got {type(module).__name__}."
            )
        weight = module._parameters.pop("weight", None)
        if weight is None:
            raise ValueError("Embedding has no registered weight to keep on CPU.")
        object.__setattr__(module, "_cpu_weight", weight)
        module.__class__ = _CPUResidentEmbedding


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

    @staticmethod
    def lookup_on_cpu(*modules):
        return legacy_lookup_on_cpu(*modules)


try:
    from mmgp import runtime as runtime
except ImportError:  # Maestro MMGP 4.0 predates the model-facing runtime module.
    runtime = _RuntimeFallback()

try:
    from mmgp import cuda_graphs as cuda_graphs
except ImportError:  # The 4.0 path runs eagerly; newer MMGP keeps its graph scopes.
    cuda_graphs = _CudaGraphsFallback()
