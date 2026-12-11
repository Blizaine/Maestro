from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from services.lora_residency import LoraResidency, adapter_set_key


class Target:
    def __init__(self):
        self._loras_adapters = {"0": None, "1": None}


def test_retained_adapters_are_deactivated_and_consumed_once(tmp_path):
    file = tmp_path / "adapter.safetensors"
    file.write_bytes(b"adapter")
    key = adapter_set_key([file], ("test-model", 4, 0), available_ram=12 * 1024**3)
    model, residency = Target(), LoraResidency()
    calls = []
    assert residency.retain(model, key, deactivate=lambda owner: calls.append(("off", owner)))
    assert residency.take(model, key, unload=lambda owner: calls.append(("unload", owner))) == ["0", "1"]
    assert residency.take(model, key, unload=lambda owner: calls.append(("unload", owner))) == []
    assert calls == [("off", model)]


def test_file_change_model_change_and_low_ram_invalidate_retention(tmp_path):
    file = tmp_path / "adapter.safetensors"
    file.write_bytes(b"initial")
    model, residency = Target(), LoraResidency()
    settings = ("test-model", 4, 0)
    key = adapter_set_key([file], settings, available_ram=12 * 1024**3)
    file.write_bytes(b"replacement")
    replacement = adapter_set_key([file], settings, available_ram=12 * 1024**3)
    assert replacement != key
    assert adapter_set_key([file], settings, available_ram=6 * 1024**3) is None
    for new_owner, new_key in [(model, replacement), (Target(), key), (model, None)]:
        assert residency.retain(model, key, deactivate=lambda _: None)
        unloaded = []
        assert residency.take(new_owner, new_key, unload=unloaded.append) == []
        assert unloaded == [model]
