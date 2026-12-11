"""Check hard limits declared by experimental native model definitions."""
from __future__ import annotations

_HARDWARE_LIMITS = (
    ("minimum_system_ram_gib", "ram_gb", "system RAM"),
    ("minimum_vram_gib", "gpu_vram_gb", "GPU VRAM"),
)


def has_hardware_requirements(model: dict) -> bool:
    return any(model.get(minimum_key) for minimum_key, _, _ in _HARDWARE_LIMITS)


def unmet_hardware_requirements(model: dict, system: dict) -> list[str]:
    missing = []
    for minimum_key, actual_key, label in _HARDWARE_LIMITS:
        required = float(model.get(minimum_key) or 0.0)
        if required <= 0:
            continue
        available = float(system.get(actual_key) or 0.0)
        # Drivers and system firmware reserve a small part of installed memory.
        if available + 0.25 < required:
            missing.append(
                f"Requires {required:g} GiB of {label}. "
                f"This workstation reports {available:g} GiB."
            )
    return missing
