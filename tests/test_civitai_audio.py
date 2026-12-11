from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
from types import ModuleType
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from services.civitai_audio import install_yue2_artist_bundle, validate_ace_step_adapter


_DTYPE_BYTES = {"F16": 2, "F32": 4, "BF16": 2}


def _write_header_only_safetensors(path: Path, tensors: dict[str, tuple[int, ...]]) -> None:
    header = {}
    payload = bytearray()
    for name, shape in tensors.items():
        count = math.prod(shape) if shape else 1
        start = len(payload)
        end = start + count * _DTYPE_BYTES["F16"]
        header[name] = {"dtype": "F16", "shape": list(shape), "data_offsets": [start, end]}
        # Deliberately use arbitrary payload bytes: the validator must not
        # deserialize or inspect tensor contents.
        payload.extend(b"\xff" * (end - start))
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def _ace_peft_pair(prefix: str, *, rank: int, incoming: int, outgoing: int) -> dict[str, tuple[int, ...]]:
    return {
        prefix + ".lora_A.default.weight": (rank, incoming),
        prefix + ".lora_B.default.weight": (outgoing, rank),
    }


def test_ace_step_validation_routes_native_1x_15_and_xl_headers(tmp_path):
    v1 = tmp_path / "v1.safetensors"
    _write_header_only_safetensors(v1, _ace_peft_pair("transformer_blocks.0.attn.to_q", rank=8, incoming=2560, outgoing=2560))
    assert validate_ace_step_adapter(v1, "ace_step_v1") is None

    v15 = tmp_path / "v15.safetensors"
    v15_tensors = _ace_peft_pair("base_model.model.layers.0.cross_attn.q_proj", rank=8, incoming=2048, outgoing=2048)
    v15_tensors.update(_ace_peft_pair("layers.0.mlp.gate_proj", rank=8, incoming=2048, outgoing=6144))
    v15_tensors["layers.0.mlp.gate_proj.alpha"] = ()
    _write_header_only_safetensors(v15, v15_tensors)
    assert validate_ace_step_adapter(v15, "ace_step_v1_5") is None

    xl = tmp_path / "xl.safetensors"
    _write_header_only_safetensors(xl, _ace_peft_pair("layers.0.cross_attn.q_proj", rank=8, incoming=2560, outgoing=4096))
    assert validate_ace_step_adapter(xl, "ace_step_v1_5_xl") is None


@pytest.mark.parametrize(
    ("architecture", "module", "incoming", "outgoing"),
    [
        ("ace_step_v1", "layers.0.cross_attn.q_proj", 2048, 2048),
        ("ace_step_v1_5", "layers.0.cross_attn.q_proj", 2560, 4096),
        ("ace_step_v1_5_xl", "layers.0.cross_attn.q_proj", 2048, 2048),
    ],
)
def test_ace_step_validation_rejects_cross_architecture_dimensions(tmp_path, architecture, module, incoming, outgoing):
    path = tmp_path / "other.safetensors"
    _write_header_only_safetensors(path, _ace_peft_pair(module, rank=8, incoming=incoming, outgoing=outgoing))
    with pytest.raises(ValueError):
        validate_ace_step_adapter(path, architecture)


def test_ace_step_validation_rejects_dora_magnitude_adapter(tmp_path):
    path = tmp_path / "dora.safetensors"
    tensors = _ace_peft_pair("layers.0.cross_attn.q_proj", rank=8, incoming=2048, outgoing=2048)
    tensors["base_model.model.layers.0.cross_attn.q_proj.lora_magnitude_vector.default"] = (2048,)
    _write_header_only_safetensors(path, tensors)
    with pytest.raises(ValueError, match="DoRA"):
        validate_ace_step_adapter(path, "ace_step_v1_5")


def test_ace_step_validation_rejects_mmgp_dora_scale(tmp_path):
    path = tmp_path / "dora_scale.safetensors"
    tensors = _ace_peft_pair("layers.0.cross_attn.q_proj", rank=8, incoming=2048, outgoing=2048)
    tensors["layers.0.cross_attn.q_proj.dora_scale"] = (1, 2048)
    _write_header_only_safetensors(path, tensors)
    with pytest.raises(ValueError, match="DoRA"):
        validate_ace_step_adapter(path, "ace_step_v1_5")


def test_ace_step_validation_rejects_non_native_or_incomplete_schemes(tmp_path):
    path = tmp_path / "unsupported.safetensors"
    _write_header_only_safetensors(path, _ace_peft_pair("lora_unet_transformer_blocks_0_attn_to_q", rank=8, incoming=2560, outgoing=2560))
    with pytest.raises(ValueError, match="module"):
        validate_ace_step_adapter(path, "ace_step_v1")

    incomplete = tmp_path / "incomplete.safetensors"
    _write_header_only_safetensors(incomplete, {"layers.0.cross_attn.q_proj.lora_A.weight": (8, 2048)})
    with pytest.raises(ValueError, match="A/B"):
        validate_ace_step_adapter(incomplete, "ace_step_v1_5")


def test_ace_step_validation_rejects_bad_header_and_target(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(b"not safetensors")
    with pytest.raises(ValueError):
        validate_ace_step_adapter(path, "ace_step_v1_5")
    with pytest.raises(ValueError, match="target"):
        validate_ace_step_adapter(path, "ace_step_unknown")


def _stub_yue2_import_packages(monkeypatch) -> None:
    app = Path(__file__).resolve().parents[1] / "app"
    for name, relative in (("models", "models"), ("models.TTS", "models/TTS"), ("models.TTS.yue2", "models/TTS/yue2")):
        package = ModuleType(name)
        package.__path__ = [str(app / relative)]
        monkeypatch.setitem(sys.modules, name, package)


def _native_yue2_bundle(tmp_path: Path, monkeypatch) -> Path:
    _stub_yue2_import_packages(monkeypatch)
    import torch

    from models.TTS.yue2.artist_adapter import target_shapes
    from services.music_styles import save_style

    ar = {}
    nar = {}
    for branch, tensors in (("ar", ar), ("nar", nar)):
        for name, input_size, output_size in target_shapes(branch):
            tensors[name + ".A"] = torch.zeros((1, input_size), dtype=torch.float16)
            tensors[name + ".B"] = torch.zeros((output_size, 1), dtype=torch.float16)
    for name, shape in (("vae2llm.weight", (2048, 64)), ("vae2llm.bias", (2048,)),
                        ("llm2vae.weight", (64, 2048)), ("llm2vae.bias", (64,))):
        nar[name] = torch.zeros(shape, dtype=torch.float16)

    source_root = tmp_path / "source"
    manifest = save_style("Native bundle", "native-trigger", ar, nar, root=source_root)
    source = source_root / manifest["id"]
    bundle_path = tmp_path / "artist-style.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for filename in ("style.json", "ar.safetensors", "nar.safetensors"):
            archive.write(source / filename, filename)
    return bundle_path


def test_install_yue2_artist_bundle_validates_and_publishes_atomically(tmp_path, monkeypatch):
    from services.music_styles import load_style

    bundle = _native_yue2_bundle(tmp_path, monkeypatch)
    library = tmp_path / "library"
    existing = library / "keep-this-style"
    existing.mkdir(parents=True)
    (existing / "user-data.txt").write_text("preserve", encoding="utf-8")

    before_install_called = []

    def before_install():
        before_install_called.append(True)
        assert not list(library.glob("*/style.json"))

    manifest = install_yue2_artist_bundle(bundle, root=library, before_install=before_install)
    assert before_install_called == [True]
    assert manifest["id"]
    assert manifest["id"] != "keep-this-style"
    assert load_style(manifest["id"], root=library, verify=True) == manifest
    assert (existing / "user-data.txt").read_text(encoding="utf-8") == "preserve"
    assert not list(library.glob(".yue2-import-*"))


def test_install_yue2_artist_bundle_rejects_extra_members_without_publication(tmp_path, monkeypatch):
    bundle = _native_yue2_bundle(tmp_path, monkeypatch)
    expanded = tmp_path / "extra-member.zip"
    with zipfile.ZipFile(bundle, "r") as source, zipfile.ZipFile(expanded, "w") as destination:
        for entry in source.infolist():
            destination.writestr(entry.filename, source.read(entry.filename))
        destination.writestr("../escape.txt", "no")

    library = tmp_path / "library"
    keep = library / "existing"
    keep.mkdir(parents=True)
    (keep / "marker").write_text("safe", encoding="utf-8")
    with pytest.raises(ValueError, match="only its manifest"):
        install_yue2_artist_bundle(expanded, root=library)
    assert (keep / "marker").read_text(encoding="utf-8") == "safe"
    assert not list(library.glob("*/style.json"))
    assert not list(library.glob(".yue2-import-*"))


def test_install_yue2_artist_bundle_checks_checksums_and_calls_preinstall(tmp_path, monkeypatch):
    bundle = _native_yue2_bundle(tmp_path, monkeypatch)
    corrupted = tmp_path / "bad-checksum.zip"
    with zipfile.ZipFile(bundle, "r") as source:
        items = {entry.filename: source.read(entry.filename) for entry in source.infolist()}
    manifest = json.loads(items["style.json"])
    manifest["ar"]["sha256"] = "0" * 64
    items["style.json"] = json.dumps(manifest).encode("utf-8")
    with zipfile.ZipFile(corrupted, "w", compression=zipfile.ZIP_STORED) as destination:
        for name, value in items.items():
            destination.writestr(name, value)

    library = tmp_path / "library"
    library.mkdir()
    called = []
    with pytest.raises(ValueError, match="changed since"):
        install_yue2_artist_bundle(corrupted, root=library, before_install=lambda: called.append(True))
    assert called == []
    assert not list(library.glob("*/style.json"))

    def cancel_before_install():
        called.append(True)
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        install_yue2_artist_bundle(bundle, root=library, before_install=cancel_before_install)
    assert called == [True]
    assert not list(library.glob("*/style.json"))
    assert not list(library.glob(".yue2-import-*"))
