from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))


from models.minimax_h3 import reference_compression as compression
from models.minimax_h3.packing import MiniMaxH3PackedSequence


def _full_definition():
    return {
        "minimax_h3_full_checkpoint": True,
        "omni_reference": True,
        "minimax_h3_lora_workflow": "ref2va",
    }


def _layout():
    sequence_length = 12
    return MiniMaxH3PackedSequence(
        sequence_length=sequence_length,
        position_ids=torch.arange(sequence_length * 3, dtype=torch.float64).view(
            sequence_length, 3
        ),
        token_tags=torch.tensor([1, 1, 0, 2, 2, 0, 2, 0, 2, 0, 2, 0]),
        video_indices=torch.tensor([2, 5, 8, 11]),
        audio_indices=torch.tensor([3, 4, 6, 7, 9, 10]),
        text_indices=torch.tensor([0, 1]),
        num_condition_video_rows=3,
        num_condition_audio_rows=5,
        num_target_condition_audio_latents=1,
        num_target_condition_video_rows=1,
    )


def test_normalize_off_and_on_values():
    assert compression.normalize_h3_reference_compression(None) == "off"
    assert compression.normalize_h3_reference_compression(False) == "off"
    assert compression.normalize_h3_reference_compression({}) == "off"
    assert compression.normalize_h3_reference_compression({"h3_reference_compression": True}) == "on"
    assert compression.normalize_h3_reference_compression("enabled") == "on"
    with pytest.raises(ValueError, match="Off or On"):
        compression.normalize_h3_reference_compression("maybe")


def test_capability_requires_exact_full_ref2va_and_row_hook(monkeypatch):
    monkeypatch.setattr(compression, "_row_scoped_lora_available", lambda: True)
    assert compression.h3_reference_compression_capability(
        "minimax_h3_ref2va_full", _full_definition()
    ) == (True, None)
    assert not compression.h3_reference_compression_capability(
        "custom_h3_full", _full_definition()
    )[0]
    monkeypatch.setattr(compression, "_row_scoped_lora_available", lambda: False)
    available, reason = compression.h3_reference_compression_capability(
        "minimax_h3_ref2va_full", _full_definition()
    )
    assert not available
    assert "MMGP" in reason


def test_request_allows_empty_defaults_and_trusted_native_history(monkeypatch):
    monkeypatch.setattr(compression, "_row_scoped_lora_available", lambda: True)
    request = {
        "custom_settings": {
            "h3_reference_compression": "on",
            "first_block_cache": False,
            "spectrum_cache": "off",
        },
        "generation_mode": "video",
        "input_masks": [],
        "outpainting_dims": {},
        "input_video": object(),
        "input_frames": object(),
        "prefix_frames_count": 18,
        "window_start_frame_no": 106,
        "denoising_strength": 1,
    }
    assert compression.validate_h3_reference_compression_request(
        request,
        _full_definition(),
        model_type="minimax_h3_ref2va_full",
    ) == "on"


def test_request_rejects_incompatible_modes(monkeypatch):
    monkeypatch.setattr(compression, "_row_scoped_lora_available", lambda: True)
    base = {
        "custom_settings": {"h3_reference_compression": "on"},
        "generation_mode": "video",
    }
    with pytest.raises(ValueError, match="only for video"):
        compression.validate_h3_reference_compression_request(
            {**base, "generation_mode": "image"},
            _full_definition(),
            model_type="minimax_h3_ref2va_full",
        )
    with pytest.raises(ValueError, match="source-video"):
        compression.validate_h3_reference_compression_request(
            {**base, "input_video": object()},
            _full_definition(),
            model_type="minimax_h3_ref2va_full",
        )
    with pytest.raises(ValueError, match="attention"):
        compression.validate_h3_reference_compression_request(
            {**base, "override_attention": "sol3"},
            _full_definition(),
            model_type="minimax_h3_ref2va_full",
        )
    with pytest.raises(ValueError, match="ordinary Full Ref2VA"):
        compression.validate_h3_reference_compression_request(
            base,
            {**_full_definition(), "minimax_h3_fused_turbo": True},
            model_type="minimax_h3_ref2va_full",
        )


def test_layout_compaction_preserves_audio_roles_and_rotary_positions():
    old = _layout()
    keep = torch.tensor([True, False])
    compacted, kept_reference_indices = compression.compact_ref2va_packed_layout(
        old,
        keep,
        keyframe_video_rows=1,
    )
    sequence_keep = torch.ones(old.sequence_length, dtype=torch.bool)
    sequence_keep[8] = False
    assert compacted.sequence_length == 11
    assert torch.equal(compacted.position_ids, old.position_ids[sequence_keep])
    assert torch.equal(compacted.token_tags, old.token_tags[sequence_keep])
    assert torch.equal(compacted.video_indices, torch.tensor([2, 5, 10]))
    assert torch.equal(compacted.audio_indices, torch.tensor([3, 4, 6, 7, 8, 9]))
    assert torch.equal(compacted.text_indices, old.text_indices)
    assert compacted.num_condition_video_rows == 2
    assert compacted.num_condition_audio_rows == old.num_condition_audio_rows
    assert compacted.num_target_condition_audio_latents == old.num_target_condition_audio_latents
    assert compacted.num_target_condition_video_rows == old.num_target_condition_video_rows
    assert torch.equal(kept_reference_indices, torch.tensor([5]))


def test_all_kept_mask_is_an_unchanged_off_style_layout_path():
    old = _layout()
    compacted, kept_reference_indices = compression.compact_ref2va_packed_layout(
        old,
        torch.tensor([True, True]),
        keyframe_video_rows=1,
    )
    assert compacted is old
    assert torch.equal(kept_reference_indices, torch.tensor([5, 8]))


def test_row_scoped_adapter_changes_only_selected_projection_rows():
    pytest.importorskip(
        "optimum.quanto",
        reason="MMGP row-hook tests require the application's pinned optional quantization dependencies",
    )
    from mmgp import offload

    model = SimpleNamespace(_loras_row_scoped_adapters={"hidden": "pinned.safetensors"})
    rows = offload.make_row_scoped_lora_rows(
        model,
        "hidden",
        torch.tensor([1, 4]),
        sequence_length=5,
    )
    lora_data = {
        "hidden": [None, None, None, None, 1.0, {}],
        "hidden_GPU": [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[1.0], [2.0]]),
            None,
            None,
            1.0,
            {},
        ],
    }
    module = torch.nn.Linear(2, 2, bias=False)
    module.weight.data.zero_()
    inputs = torch.arange(10, dtype=torch.float32).view(1, 5, 2)
    baseline = torch.zeros((1, 5, 2))

    assert offload._apply_row_scoped_lora(
        model, module, lora_data, inputs, baseline
    ) is baseline

    with rows.on():
        with offload.row_scoped_lora_range(0, 5):
            output = offload._apply_row_scoped_lora(
                model, module, lora_data, inputs, baseline.clone()
            )
    changed = (output != 0).any(dim=-1).flatten().tolist()
    assert changed == [False, True, False, False, True]
    assert torch.equal(output[0, 1], torch.tensor([2.0, 4.0]))
    assert torch.equal(output[0, 4], torch.tensor([8.0, 16.0]))


def test_row_scoped_adapter_moves_only_the_target_layer_and_releases_temporary_gpu_copy(monkeypatch):
    pytest.importorskip(
        "optimum.quanto",
        reason="MMGP row-hook tests require the application's pinned optional quantization dependencies",
    )
    from mmgp import offload

    model = SimpleNamespace(_loras_row_scoped_adapters={"hidden": "pinned.safetensors"})
    rows = offload.make_row_scoped_lora_rows(
        model,
        "hidden",
        torch.tensor([1, 4]),
        sequence_length=5,
    )
    loras_data = {
        "hidden": [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[1.0], [2.0]]),
            None,
            None,
            1.0,
            {},
        ]
    }
    manager = object.__new__(offload.offload)
    real_move_loras = manager._move_loras
    moved = []

    def move_loras(active_adapters, loras_modules, to_gpu, owner, skip_idle=False):
        assert active_adapters == []
        assert to_gpu is True
        assert owner is model
        assert list(loras_modules.values()) == [loras_data]
        moved.append(tuple(loras_modules))
        return real_move_loras(
            active_adapters,
            loras_modules,
            to_gpu,
            owner,
            skip_idle=skip_idle,
        )

    monkeypatch.setattr(manager, "_move_loras", move_loras)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    module = torch.nn.Linear(2, 2, bias=False)
    module.weight.data.zero_()
    inputs = torch.arange(10, dtype=torch.float32).view(1, 5, 2)

    with rows.on():
        with offload.row_scoped_lora_range(0, 5):
            output = offload._apply_row_scoped_lora(
                model,
                module,
                loras_data,
                inputs,
                torch.zeros((1, 5, 2)),
                manager=manager,
            )

    assert len(moved) == 1
    assert moved[0] == (module,)
    assert "hidden_GPU" not in loras_data
    assert (output != 0).any(dim=-1).flatten().tolist() == [False, True, False, False, True]


def test_row_adapter_cleanup_leaves_global_loras_untouched():
    pytest.importorskip(
        "optimum.quanto",
        reason="MMGP row-hook tests require the application's pinned optional quantization dependencies",
    )
    from mmgp import offload

    model = SimpleNamespace(
        _loras_row_scoped_adapters={"hidden": "pinned.safetensors"},
        _loras_model_data={
            object(): {
                "global": ["cpu factors"],
                "global_GPU": ["gpu factors"],
                "hidden": ["hidden factors"],
                "hidden_GPU": ["hidden gpu factors"],
            }
        },
        _loras_adapters={"0": "user.safetensors", "hidden": "pinned.safetensors"},
        _loras_active_adapters=["0"],
        _loras_scaling={"0": 0.75, "hidden": 1.0},
    )
    assert offload.unload_row_scoped_lora(model, "hidden")
    module_data = next(iter(model._loras_model_data.values()))
    assert "hidden" not in module_data and "hidden_GPU" not in module_data
    assert "global" in module_data and "global_GPU" in module_data
    assert model._loras_active_adapters == ["0"]
    assert model._loras_adapters == {"0": "user.safetensors"}
    assert model._loras_scaling == {"0": 0.75}
