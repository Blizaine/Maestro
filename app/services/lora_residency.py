"""Bounded reuse of an inactive MMGP adapter set on one loaded model."""

import os
import weakref


def adapter_set_key(paths, model_settings, *, available_ram):
    # Leave room for the next generation and avoid pinning large adapters
    # between jobs. Size refers to the files MMGP actually consumed.
    budget = min(1024 ** 3, available_ram - 8 * 1024 ** 3)
    if not paths or budget <= 0:
        return None
    files = []
    total_bytes = 0
    try:
        for path in paths:
            path = os.path.realpath(path)
            details = os.stat(path)
            files.append((path, details.st_size, details.st_mtime_ns, details.st_ino))
            total_bytes += details.st_size
    except (OSError, TypeError):
        return None
    if total_bytes > budget:
        return None
    return (tuple(files), model_settings)


class LoraResidency:
    def __init__(self):
        self._entry = None

    def take(self, target, key, *, unload):
        entry, self._entry = self._entry, None
        if entry is None:
            return []
        previous, previous_key, adapters = entry
        previous = previous()
        if (
            target is not None and previous is target and key is not None
            and key == previous_key and getattr(target, "_loras_adapters", None) is adapters
        ):
            return list(adapters)
        if previous is not None:
            unload(previous)
        return []

    def retain(self, target, key, *, deactivate):
        adapters = getattr(target, "_loras_adapters", None)
        if key is None or not adapters:
            return False
        deactivate(target)
        self._entry = (weakref.ref(target), key, adapters)
        return True

    def clear(self, *, unload):
        self.take(None, None, unload=unload)
