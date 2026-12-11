from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

APP = Path(__file__).resolve().parents[1] / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from models.lingbot_map2 import attention_cache
from models.lingbot_map2.attention import qkv_attention
from models.lingbot_map2.lingbot_handler import ARCH, REVISION, SOURCE_SHA256, family_handler
from models.lingbot_map2.mesh3d import points_to_splats, splats_to_ply, write_points_ply
from models.lingbot_map2.pipeline import arrival_groups, cameras, pack_scene_archive, views, working_size
from models.lingbot_map2.settings import normalize_settings
from models.lingbot_map2.prepare_checkpoint import CONFIG_SHA256, SHA256, prepare
from models.lingbot_map2.video import tensor_video_to_rgb


def test_default_pins_official_noncommercial_checkpoint_and_config():
    default = json.loads((APP / "defaults" / f"{ARCH}.json").read_text(encoding="utf-8"))["model"]
    filename = "lingbot_map2_model_weights.pt"
    source = default["download_sources"][filename]
    assert default["URLs"] == [filename]
    assert source["url"].endswith(f"/{REVISION}/model_weights.pt")
    assert source["sha256"] == SOURCE_SHA256 == SHA256
    assert source["size_bytes"] == 4_627_630_248
    assert "CC BY-NC 4.0" in default["license_name"]
    assert CONFIG_SHA256 == "e42d91271d05bf28e87f224713f2848af6d6b23ce70f94e06117c216b6e8f491"


def test_handler_exposes_only_scene_reconstruction_inputs_and_contract():
    assert family_handler.query_supported_types() == [ARCH]
    assert Path(family_handler.get_lora_dir(ARCH, None, "user-loras")).as_posix().endswith(
        f"user-loras/{ARCH}"
    )
    files = family_handler.query_model_files([], ARCH)
    assert files[0]["revision"] == REVISION
    assert files[0]["targetFolderList"] == [ARCH]
    assert files[0]["fileList"] == [["config.json"]]
    definition = family_handler.query_model_def(ARCH)
    assert definition["scene_reconstruction"] is True
    assert definition["runtime_custom_settings"] == ["acknowledge_lingbot_noncommercial"]
    assert "CC BY-NC 4.0" in family_handler.validate_generative_settings(
        ARCH, {}, {"video_prompt_type": "I", "image_refs": [object()] * 8}
    )
    acknowledged = {"custom_settings": {"acknowledge_lingbot_noncommercial": True}}
    assert "eight" in family_handler.validate_generative_settings(
        ARCH, {}, {**acknowledged, "video_prompt_type": "I", "image_refs": [object()] * 7}
    ).lower()
    assert family_handler.validate_generative_settings(
        ARCH, {}, {**acknowledged, "video_prompt_type": "I", "image_refs": [object()] * 8}
    ) is None
    assert family_handler.validate_generative_settings(
        ARCH, {}, {**acknowledged, "video_prompt_type": "V", "video_guide": "scene.mp4", "image_refs": []}
    ) is None


def test_lingbot_archive_and_decoded_video_contract(tmp_path):
    rgb = tensor_video_to_rgb(torch.zeros(3, 8, 4, 6))
    assert rgb.shape == (8, 4, 6, 3)
    assert rgb.dtype.name == "uint8"

    bundle = pack_scene_archive(
        b"scene", b"points", b'{"views": []}', ["photo-1.png"], (512, 288),
        {"max_frames": 32, "max_points": 1000}, b"depth",
    )
    import io
    from zipfile import ZipFile

    with ZipFile(io.BytesIO(bundle)) as archive:
        assert set(archive.namelist()) == {
            "scene.ply", "points.ply", "cameras.json", "depth_confidence.npz", "manifest.json",
        }
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["model_revision"] == REVISION
        assert "CC BY-NC 4.0" in manifest["license"]

    from app.services.worlds_runtime import persist_reconstruction_sidecar

    preview = tmp_path / "scene.png"
    preview.write_bytes(b"preview")
    saved = persist_reconstruction_sidecar(preview, {".lingbot.zip": bundle})
    assert Path(saved) == preview.with_suffix(".lingbot.zip")
    assert Path(saved).read_bytes() == bundle


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, False), ("0", False), ("Off", False), (1, True), ("1", True), ("On", True)],
)
def test_depth_export_dropdown_values_are_normalized(value, expected):
    settings = normalize_settings({"export_depth": value})
    assert settings["export_depth"] is expected

    if not expected:
        bundle = pack_scene_archive(
            b"scene", b"points", b'{"views": []}', ["photo-1.png"], (512, 288), settings,
        )
        import io
        from zipfile import ZipFile

        with ZipFile(io.BytesIO(bundle)) as archive:
            assert "depth_confidence.npz" not in archive.namelist()


def test_reconstruction_geometry_contracts():
    assert working_size(1920, 1080) == (512, 288)
    assert working_size(1080, 1920) == (288, 512)
    assert list(arrival_groups(8, 1)) == [[(0, 8, False)]]
    assert list(arrival_groups(10, 1)) == [[(0, 8, True)], [(8, 1, True), (9, 1, False)]]

    codes = torch.zeros(2, 9)
    codes[:, 6] = 1  # identity quaternion, x y z w
    codes[:, 7:] = torch.tensor([0.8, 1.0])
    pose, intrinsics = cameras(codes, 512, 288)
    assert pose.shape == (2, 4, 4)
    assert torch.allclose(pose[0], torch.eye(4))
    assert intrinsics.shape == (2, 3, 3)
    with pytest.raises(ValueError, match="valid cameras"):
        cameras(torch.zeros(1, 9), 512, 288)


def test_ordered_photo_views_prepare_without_video():
    photos = [Image.new("RGB", (800, 400), (index, 20, 30)) for index in range(8)]
    total, size, frames = views(photos, None, max_frames=32)
    try:
        assert total == 8
        assert size == (512, 256)
        first_name, first_image = next(frames)
        assert first_name == "photo 1"
        assert first_image.shape == (256, 512, 3)
        assert first_image[0, 0].max().item() <= 1
    finally:
        frames.close()


def test_groupwise_q8_cache_round_trips_with_bounded_error():
    values = torch.linspace(-3, 3, 1 * 5 * 2 * 64).reshape(1, 5, 2, 64)
    encoded = torch.empty_like(values, dtype=torch.int8)
    scales = torch.empty((1, 5, 2, 2), dtype=torch.float16)
    decoded = torch.empty_like(values, dtype=torch.bfloat16)
    attention_cache.quantize_q8_into(values, encoded, scales)
    attention_cache.dequantize_q8_into(decoded, encoded, scales)
    assert (decoded.float() - values).abs().max().item() < 0.04


@pytest.mark.parametrize("with_prefix", [False, True])
def test_streaming_attention_matches_torch_sdpa(with_prefix):
    torch.manual_seed(7)
    batch, tokens, hidden, heads, dim = 1, 3, 16, 4, 4
    x = torch.randn(batch, tokens, hidden)
    projections = [torch.nn.Linear(hidden, hidden, bias=False) for _ in range(3)]
    output = torch.nn.Linear(hidden, hidden, bias=False)
    query, key, value = [layer(x).reshape(batch, tokens, heads, dim) for layer in projections]
    prefix = None
    if with_prefix:
        prefix = (torch.randn(batch, 2, heads, dim), torch.randn(batch, 2, heads, dim))
    joined_key = torch.cat((prefix[0], key), dim=1) if prefix else key
    joined_value = torch.cat((prefix[1], value), dim=1) if prefix else value
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2), joined_key.transpose(1, 2), joined_value.transpose(1, 2), dropout_p=0
    ).transpose(1, 2).flatten(2)
    expected = output(expected)
    residual = torch.randn_like(expected)
    original = residual.clone()
    gate = torch.linspace(0.5, 1.5, hidden)

    qkv_attention(
        [x.clone()], *projections, heads, dim, lambda q, k, group: None,
        kv_prefix=prefix, out_proj=output, residual=residual, gate=gate,
    )
    assert torch.allclose(residual, original + expected * gate, atol=1e-6, rtol=1e-6)


def test_ply_exports_include_splats_and_coloured_points():
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, -1.0]])
    colors = torch.tensor([[1.0, 0.0, 0.25], [0.1, 0.7, 1.0]])
    splats = points_to_splats(points, colors, scale=0.05)
    gaussian = splats_to_ply(splats["means"], splats["scales"], splats["rotations"], splats["opacities"], splats["sh_dc"])
    cloud = write_points_ply(points, colors)
    assert gaussian.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"comment sh_degree 0" in gaussian.split(b"end_header\n", 1)[0]
    assert cloud.startswith(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n")


def test_checkpoint_converter_rejects_an_unrelated_file_before_loading(tmp_path, monkeypatch):
    checkpoint = tmp_path / "untrusted.pt"
    checkpoint.write_bytes(b"not a torch checkpoint")
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")

    def unsafe_load(*args, **kwargs):
        raise AssertionError("weights_only checkpoint loader must not run for an unverified source")

    monkeypatch.setattr(torch, "load", unsafe_load)
    with pytest.raises(ValueError, match="official Base Streaming"):
        prepare(checkpoint, tmp_path / "out", config_path=config)


def test_lora_mapping_and_local_runtime_helpers_import_without_model_weights():
    from shared.utils.lora_mapping import convert_lora_keys
    from models.lingbot_map2.pipeline import Pipeline
    from models.lingbot_map2.runtime import runtime

    assert callable(convert_lora_keys)
    assert callable(Pipeline)
    assert runtime.execution_device(torch.nn.Linear(2, 2)).type in {"cpu", "cuda"}
