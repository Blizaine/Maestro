"""Compatibility services for the optional Iris route on Maestro MMGP 4.0."""

from __future__ import annotations

import torch


class _CPURecord:
    def __init__(self, stream):
        self.stream = stream
        self.value = None
        self.device = torch.device("cpu")
        stream.records.append(self)

    def write(self, tensor, capacity=None):
        self.device = tensor.device
        self.value = tensor.detach().to("cpu", copy=True)

    def read(self):
        if self.value is None:
            raise RuntimeError("Iris requested a VAE history record before it was stored.")
        return self.value.to(self.device, non_blocking=False)

    def prefetch(self):
        return None


class _CPUStateStream:
    def __init__(self):
        self.records = []

    def new_record(self):
        return _CPURecord(self)

    def release(self):
        for record in self.records:
            record.value = None
        self.records.clear()


class _CPUStateRing:
    """Small compatibility ring storing the Q8 payload in pageable host RAM."""

    def __init__(self, blocks):
        self.blocks = len(blocks)
        self.values = {}

    def reserve(self, layer, shapes):
        current = self.values.get(layer)
        requested = [(tuple(shape), dtype) for shape, dtype in shapes]
        if current is None or [(tuple(value.shape), value.dtype) for value in current] != requested:
            current = [torch.empty(shape, dtype=dtype, device="cpu") for shape, dtype in requested]
            self.values[layer] = current
        return current

    def store(self, layer, handle, current=False, rows=None, skip=None):
        # Iris writes its packed Q8 rows into ``handle`` before calling store.
        return handle

    def update(self, layer, rows, skip=None):
        # The cached rows are updated in place by IrisHistory.prefix().
        return None

    def release(self):
        self.values.clear()


class _RuntimeCompat:
    @staticmethod
    def execution_device(module):
        forced = getattr(module, "_force_device", None)
        if forced is not None:
            return torch.device(forced)
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        for tensor in (*module.parameters(), *module.buffers()):
            if not tensor.is_meta:
                return tensor.device
        return torch.device("cpu")

    @staticmethod
    def state_ring(blocks, name="Iris history", resident=False):
        del name, resident
        return _CPUStateRing(blocks)

    @staticmethod
    def state_stream(module, name="Iris state"):
        del module, name
        return _CPUStateStream()

    @staticmethod
    def free_vram():
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.mem_get_info()[0])

    @staticmethod
    def pass_weight_bytes(module):
        return sum(tensor.numel() * tensor.element_size() for tensor in module.parameters())

    @staticmethod
    def ensure_loaded(module):
        # MMGP's normal module hooks load weights as Iris enters each block.
        return None

    @staticmethod
    def unload(module):
        # Maestro 4.0 owns whole-model residency; its worker unloads the model
        # after generation. Keep this model-scoped adapter free of manager state.
        return None


try:
    from mmgp import runtime as runtime
except ImportError:  # Maestro 4.0 does not expose the newer streaming API.
    runtime = _RuntimeCompat()


if not all(callable(getattr(runtime, name, None)) for name in ("state_ring", "state_stream", "free_vram", "pass_weight_bytes")):
    runtime = _RuntimeCompat()
