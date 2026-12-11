from services.model_hardware import has_hardware_requirements, unmet_hardware_requirements


REQUIREMENTS = {"minimum_system_ram_gib": 96, "minimum_vram_gib": 8}


def test_full_and_lower_vram_workstations():
    assert has_hardware_requirements(REQUIREMENTS)
    assert unmet_hardware_requirements(REQUIREMENTS, {"ram_gb": 127.8, "gpu_vram_gb": 24}) == []
    for vram in [8.0, 12.0]:
        shortfalls = unmet_hardware_requirements(REQUIREMENTS, {"ram_gb": 31.8, "gpu_vram_gb": vram})
        assert len(shortfalls) == 1
        assert "96 GiB of system RAM" in shortfalls[0]


def test_small_driver_reservation_and_no_requirements():
    assert not has_hardware_requirements({})
    assert not unmet_hardware_requirements({}, {})
    assert not unmet_hardware_requirements(REQUIREMENTS, {"ram_gb": 95.9, "gpu_vram_gb": 7.9})
    assert "GPU VRAM" in unmet_hardware_requirements(REQUIREMENTS, {"ram_gb": 96, "gpu_vram_gb": 7.0})[0]
